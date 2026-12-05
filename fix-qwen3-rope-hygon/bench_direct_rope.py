import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import torch
import infinicore
from infinicore.nn.functional.rope import RopeAlgo, rope

NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
ROPE_THETA = 10000.0


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)]


def make_tables(num_tokens, dtype, device):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM))
    angles = torch.arange(num_tokens, device=device, dtype=torch.float32).unsqueeze(-1) * inv_freq
    return angles.sin().to(dtype), angles.cos().to(dtype)


def reference_rope(x, dtype, device):
    sin, cos = make_tables(x.shape[1], dtype, device)
    half = HEAD_DIM // 2
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(x.dtype)


def check(actual, reference, dtype_name):
    tolerance = 8e-2 if dtype_name == "bfloat16" else 1e-4
    if not torch.allclose(actual, reference, atol=tolerance, rtol=tolerance):
        error = (actual.float() - reference.float()).abs().max().item()
        raise RuntimeError(f"rope output mismatch: max_abs_error={error:.6g}")
    return (actual.float() - reference.float()).abs().max().item()


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--timings-csv", type=Path, required=True)
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    infini_dtype = infinicore.bfloat16 if args.dtype == "bfloat16" else infinicore.float32
    infini_device = infinicore.device(device.type, device.index or 0)
    generator = torch.Generator(device="cpu").manual_seed(2026)
    q = (torch.randn((1, args.num_tokens, NUM_Q_HEADS, HEAD_DIM), generator=generator) * 0.1).to(device=device, dtype=torch_dtype)
    k = (torch.randn((1, args.num_tokens, NUM_KV_HEADS, HEAD_DIM), generator=generator) * 0.1).to(device=device, dtype=torch_dtype)
    positions = torch.arange(args.num_tokens, device=device)
    sin, cos = make_tables(args.num_tokens, torch_dtype, device)

    q_ic = infinicore.from_torch(q)
    k_ic = infinicore.from_torch(k)
    pos_ic = infinicore.from_torch(positions)
    sin_ic = infinicore.from_torch(sin)
    cos_ic = infinicore.from_torch(cos)
    q_checked = torch.empty_like(q)
    k_checked = torch.empty_like(k)
    q_checked_ic = infinicore.from_torch(q_checked)
    k_checked_ic = infinicore.from_torch(k_checked)
    rope(q_ic, pos_ic, sin_ic, cos_ic, RopeAlgo.GPT_NEOX, out=q_checked_ic)
    rope(k_ic, pos_ic, sin_ic, cos_ic, RopeAlgo.GPT_NEOX, out=k_checked_ic)
    torch.cuda.synchronize(device)
    q_error = check(q_checked, reference_rope(q, torch_dtype, device), args.dtype)
    k_error = check(k_checked, reference_rope(k, torch_dtype, device), args.dtype)

    q_out = q_checked_ic
    k_out = k_checked_ic

    def call():
        rope(q_ic, pos_ic, sin_ic, cos_ic, RopeAlgo.GPT_NEOX, out=q_out)
        rope(k_ic, pos_ic, sin_ic, cos_ic, RopeAlgo.GPT_NEOX, out=k_out)

    call()
    torch.cuda.synchronize(device)
    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize(device)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.repeats)]
    for index in range(args.repeats):
        starts[index].record()
        call()
        ends[index].record()
    torch.cuda.synchronize(device)
    timings = [starts[index].elapsed_time(ends[index]) for index in range(args.repeats)]
    average = statistics.mean(timings)

    row = {
        "num_tokens": args.num_tokens,
        "dtype": args.dtype,
        "avg_ms": round(average, 6),
        "min_ms": round(min(timings), 6),
        "p50_ms": round(statistics.median(timings), 6),
        "p95_ms": round(percentile(timings, 0.95), 6),
        "p99_ms": round(percentile(timings, 0.99), 6),
        "max_ms": round(max(timings), 6),
        "us_per_token": round(average * 1000 / args.num_tokens, 3),
    }
    write_csv(args.csv, list(row), [row])
    timing_rows = [{
        "num_tokens": args.num_tokens,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "repeat": repeat,
        "elapsed_ms": round(elapsed, 6),
    } for repeat, elapsed in enumerate(timings, 1)]
    write_csv(args.timings_csv, ["num_tokens", "dtype", "warmup", "repeat", "elapsed_ms"], timing_rows)
    print(json.dumps({
        "label": args.label,
        **row,
        "q_max_abs_error": round(q_error, 9),
        "k_max_abs_error": round(k_error, 9),
        "allclose": True,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
