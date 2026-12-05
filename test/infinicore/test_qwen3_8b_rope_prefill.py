import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import torch
import infinicore
from infinicore.nn import RoPE

try:
    import torch_musa  # noqa: F401  # registers the MUSA backend
except ModuleNotFoundError:
    pass


NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
ROPE_THETA = 10000.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen3-8B prefill RoPE benchmark for one decoder layer"
    )
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--csv")
    parser.add_argument("--timings-csv")
    return parser.parse_args()


def percentile_nearest_rank(values, percentile):
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def make_case(num_tokens, dtype, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((1, num_tokens, NUM_Q_HEADS, HEAD_DIM), generator=generator) * 0.1).to(device=device, dtype=dtype)
    k = (torch.randn((1, num_tokens, NUM_KV_HEADS, HEAD_DIM), generator=generator) * 0.1).to(device=device, dtype=dtype)
    q_ref = q.clone()
    k_ref = k.clone()
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    return q, k, q_ref, k_ref, positions


def reference_rope(x, positions, theta):
    # x: [1, num_tokens, num_heads, head_dim], GPT-NEOX layout.
    half = HEAD_DIM // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, device=x.device, dtype=torch.float32) / HEAD_DIM))
    angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    sin = angles.sin().to(x.dtype).to(torch.float32)
    cos = angles.cos().to(x.dtype).to(torch.float32)
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    x1 = x[..., :half].to(torch.float32)
    x2 = x[..., half:].to(torch.float32)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


def check_output(actual, reference, dtype_name):
    if dtype_name == "bfloat16":
        atol = 8e-2
        rtol = 8e-2
    else:
        atol = 1e-4
        rtol = 1e-4
    if not torch.allclose(actual, reference, atol=atol, rtol=rtol):
        difference = (actual.float() - reference.float()).abs()
        max_abs_error = difference.max().item()
        raise RuntimeError(f"rope output mismatch: max_abs_error={max_abs_error:.6g}")
    difference = (actual.float() - reference.float()).abs()
    return difference.max().item()


def write_csv(path, row):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "num_tokens", "dtype", "avg_ms", "min_ms", "p50_ms", "p95_ms",
        "p99_ms", "max_ms", "us_per_token",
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
            writer.writerow({
                "num_tokens": num_tokens,
                "dtype": dtype_name,
                "warmup": warmup,
                "repeat": repeat,
                "elapsed_ms": round(elapsed_ms, 6),
            })


def main():
    args = parse_args()
    if args.num_tokens <= 0:
        raise ValueError("--num-tokens must be positive")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device(args.device)
    accelerator = torch.musa if device.type == "musa" else torch.cuda

    q, k, q_ref, k_ref, positions = make_case(args.num_tokens, dtype, args.seed, device)

    infini_dtype = infinicore.bfloat16 if args.dtype == "bfloat16" else infinicore.float32
    rope = RoPE(
        max_position_embeddings=16384,
        rope_theta=ROPE_THETA,
        head_dim=HEAD_DIM,
        dtype=infini_dtype,
        device=infinicore.device(device.type, device.index or 0),
    )

    q_ic = infinicore.from_torch(q)
    k_ic = infinicore.from_torch(k)
    pos_ic = infinicore.from_torch(positions)

    def call():
        rope(q_ic, pos_ic)
        rope(k_ic, pos_ic)

    call()
    accelerator.synchronize()

    q_reference = reference_rope(q_ref, positions, ROPE_THETA)
    k_reference = reference_rope(k_ref, positions, ROPE_THETA)
    q_error = check_output(q, q_reference, args.dtype)
    k_error = check_output(k, k_reference, args.dtype)

    result = {
        "num_tokens": args.num_tokens,
        "dtype": args.dtype,
        "q_max_abs_error": round(q_error, 9),
        "k_max_abs_error": round(k_error, 9),
        "allclose": True,
    }
    print(json.dumps(result, sort_keys=True))

    if args.bench:
        for _ in range(args.warmup):
            call()
        accelerator.synchronize()

        starts = [accelerator.Event(enable_timing=True) for _ in range(args.repeats)]
        ends = [accelerator.Event(enable_timing=True) for _ in range(args.repeats)]
        for index in range(args.repeats):
            starts[index].record()
            call()
            ends[index].record()
        accelerator.synchronize()
        timings = [starts[i].elapsed_time(ends[i]) for i in range(args.repeats)]

        if args.timings_csv:
            write_timings_csv(args.timings_csv, args.num_tokens, args.dtype, args.warmup, args.repeats, timings)
        avg_ms = statistics.mean(timings)
        row = {
            "num_tokens": args.num_tokens,
            "dtype": args.dtype,
            "avg_ms": round(avg_ms, 6),
            "min_ms": round(min(timings), 6),
            "p50_ms": round(statistics.median(timings), 6),
            "p95_ms": round(percentile_nearest_rank(timings, 0.95), 6),
            "p99_ms": round(percentile_nearest_rank(timings, 0.99), 6),
            "max_ms": round(max(timings), 6),
            "us_per_token": round(avg_ms * 1000 / args.num_tokens, 3),
        }
        print(json.dumps(row, sort_keys=True))
        if args.csv:
            write_csv(args.csv, row)


if __name__ == "__main__":
    main()
