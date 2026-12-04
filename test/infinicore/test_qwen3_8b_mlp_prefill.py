import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import infinicore
from infinicore.lib import _infinicore


HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 12288
FUSED_INTERMEDIATE_SIZE = 2 * INTERMEDIATE_SIZE
NUM_HIDDEN_LAYERS = 36


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen3-8B prefill MLP unit test with C++ computation"
    )
    parser.add_argument("--num-tokens", type=int, default=512)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--csv")
    parser.add_argument("--timings-csv")
    return parser.parse_args()


def percentile_nearest_rank(values, percentile):
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def make_case(num_tokens, dtype, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    hidden_cpu = (
        torch.randn(
            (1, num_tokens, HIDDEN_SIZE),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.08
    )
    gate_up_weight_cpu = (
        torch.randn(
            (FUSED_INTERMEDIATE_SIZE, HIDDEN_SIZE),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.03
    )
    down_weight_cpu = (
        torch.randn(
            (HIDDEN_SIZE, INTERMEDIATE_SIZE),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.03
    )

    hidden = hidden_cpu.to(device=device, dtype=dtype)
    gate_up_weight = gate_up_weight_cpu.to(device=device, dtype=dtype)
    down_weight = down_weight_cpu.to(device=device, dtype=dtype)

    gate_up_workspace = torch.empty(
        (1, num_tokens, FUSED_INTERMEDIATE_SIZE),
        device=device,
        dtype=dtype,
    )
    intermediate_workspace = torch.empty(
        (1, num_tokens, INTERMEDIATE_SIZE),
        device=device,
        dtype=dtype,
    )
    output = torch.empty_like(hidden)

    return {
        "hidden": hidden,
        "gate_up_weight": gate_up_weight,
        "down_weight": down_weight,
        "gate_up_workspace": gate_up_workspace,
        "intermediate_workspace": intermediate_workspace,
        "output": output,
    }


def reference_forward(hidden, gate_up_weight, down_weight):
    hidden_f32 = hidden.float()
    gate_up = F.linear(hidden_f32, gate_up_weight.float())
    gate, up = gate_up.chunk(2, dim=-1)
    intermediate = F.silu(gate) * up
    output = F.linear(intermediate, down_weight.float())
    return output.to(hidden.dtype)


def check_output(output, reference, dtype_name):
    if output.shape != reference.shape:
        raise RuntimeError(
            f"output shape mismatch: actual={tuple(output.shape)}, "
            f"expected={tuple(reference.shape)}"
        )
    if not torch.isfinite(output).all():
        raise RuntimeError("output contains non-finite values")

    if dtype_name == "bfloat16":
        atol = 8e-2
        rtol = 8e-2
    else:
        atol = 1e-4
        rtol = 1e-4

    if not torch.allclose(output, reference, atol=atol, rtol=rtol):
        difference = (output.float() - reference.float()).abs()
        max_abs_error = difference.max().item()
        mismatch = difference > atol + rtol * reference.float().abs()
        mismatch_count = int(mismatch.sum().item())
        raise RuntimeError(
            f"output mismatch: max_abs_error={max_abs_error:.6g}, "
            f"mismatch_count={mismatch_count}, atol={atol}, rtol={rtol}"
        )

    difference = (output.float() - reference.float()).abs()
    flat_difference = difference.flatten()
    flat_reference = reference.float().abs().flatten()
    max_abs_index = int(flat_difference.argmax().item())
    max_abs_error = flat_difference[max_abs_index].item()
    max_relative_error = (
        flat_difference[max_abs_index] / flat_reference[max_abs_index].clamp_min(1e-6)
    ).item()
    return max_abs_error, max_relative_error


def accelerator_api(device):
    return torch.musa if device.type == "musa" else torch.cuda


def benchmark(call, warmup, repeats, device):
    accelerator = accelerator_api(device)
    for _ in range(warmup):
        call()
    accelerator.synchronize()

    starts = [accelerator.Event(enable_timing=True) for _ in range(repeats)]
    ends = [accelerator.Event(enable_timing=True) for _ in range(repeats)]
    for index in range(repeats):
        starts[index].record()
        call()
        ends[index].record()
    accelerator.synchronize()
    return [starts[i].elapsed_time(ends[i]) for i in range(repeats)]


def write_csv(path, row):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "num_tokens", "dtype", "avg_ms", "min_ms", "p50_ms", "p95_ms",
        "p99_ms", "max_ms", "tokens_per_s", "tflops",
    ]
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def write_timings_csv(path, num_tokens, dtype_name, warmup, repeats, timings):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["num_tokens", "dtype", "warmup", "repeat", "elapsed_ms"]
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for repeat, elapsed_ms in enumerate(timings, start=1):
            writer.writerow(
                {
                    "num_tokens": num_tokens,
                    "dtype": dtype_name,
                    "warmup": warmup,
                    "repeat": repeat,
                    "elapsed_ms": round(elapsed_ms, 6),
                }
            )


def main():
    args = parse_args()
    if args.num_tokens <= 0:
        raise ValueError("--num-tokens must be positive")
    if args.warmup < 0 or args.repeats <= 0:
        raise ValueError("--warmup must be >= 0 and --repeats must be positive")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device(args.device)
    if device.type not in ("cuda", "musa"):
        raise ValueError("this test currently requires a CUDA or MUSA device")
    if device.index not in (None, 0):
        raise ValueError(
            "use cuda:0/musa:0 and visible devices to select a physical GPU"
        )
    if device.type == "musa":
        import torch_musa  # noqa: F401  # registers the MUSA backend

    case = make_case(args.num_tokens, dtype, args.seed, device)

    # Wrap once so the benchmark does not include torch-to-infinicore wrapper creation.
    hidden_ic = infinicore.from_torch(case["hidden"])
    gate_up_weight_ic = infinicore.from_torch(case["gate_up_weight"])
    down_weight_ic = infinicore.from_torch(case["down_weight"])
    gate_up_workspace_ic = infinicore.from_torch(case["gate_up_workspace"])
    intermediate_workspace_ic = infinicore.from_torch(case["intermediate_workspace"])
    output_ic = infinicore.from_torch(case["output"])

    def call():
        return _infinicore.qwen3_8b_mlp_prefill_(
            output_ic._underlying,
            hidden_ic._underlying,
            gate_up_weight_ic._underlying,
            down_weight_ic._underlying,
            gate_up_workspace_ic._underlying,
            intermediate_workspace_ic._underlying,
        )

    call()
    accelerator_api(device).synchronize()
    reference = reference_forward(
        case["hidden"], case["gate_up_weight"], case["down_weight"]
    )
    max_abs_error, max_relative_error = check_output(
        case["output"], reference, args.dtype
    )

    result = {
        "num_tokens": args.num_tokens,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "dtype": args.dtype,
        "max_abs_error": round(max_abs_error, 9),
        "max_relative_error": round(max_relative_error, 9),
        "allclose": True,
    }

    print(json.dumps(result, sort_keys=True))

    del reference
    accelerator_api(device).empty_cache()

    if args.bench:
        timings = benchmark(call, args.warmup, args.repeats, device)
        if args.timings_csv:
            write_timings_csv(
                args.timings_csv,
                args.num_tokens,
                args.dtype,
                args.warmup,
                args.repeats,
                timings,
            )
        avg_ms = statistics.mean(timings)
        flops = (
            args.num_tokens
            * NUM_HIDDEN_LAYERS
            * 6
            * HIDDEN_SIZE
            * INTERMEDIATE_SIZE
        )
        row = {
            "num_tokens": args.num_tokens,
            "dtype": args.dtype,
            "avg_ms": round(avg_ms, 6),
            "min_ms": round(min(timings), 6),
            "p50_ms": round(statistics.median(timings), 6),
            "p95_ms": round(percentile_nearest_rank(timings, 0.95), 6),
            "p99_ms": round(percentile_nearest_rank(timings, 0.99), 6),
            "max_ms": round(max(timings), 6),
            "tokens_per_s": round(args.num_tokens / (avg_ms / 1000), 2),
            "tflops": round(flops / (avg_ms / 1000) / 1e12, 3),
        }
        print(json.dumps(row, sort_keys=True))
        if args.csv:
            write_csv(args.csv, row)


if __name__ == "__main__":
    main()
