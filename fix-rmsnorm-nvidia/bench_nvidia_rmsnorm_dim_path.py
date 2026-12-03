#!/usr/bin/env python3
"""Benchmark the NVIDIA RMSNorm dim<=128 warp fast path."""

from __future__ import annotations

import argparse
import csv

import torch
import infinicore
from infinicore.nn.functional import rms_norm as infini_rms_norm


CASES = [
    ("dim32", (4096, 32, 32)),
    ("dim64", (4096, 32, 64)),
    ("dim96", (4096, 32, 96)),
    ("dim128", (4096, 32, 128)),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def bench_case(name: str, shape: tuple[int, ...], warmup: int, iterations: int) -> dict:
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(shape[-1], dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)

    x_ic = infinicore.from_torch(x)
    w_ic = infinicore.from_torch(weight)
    out_ic = infinicore.from_torch(out)

    infini_rms_norm(x_ic, [shape[-1]], w_ic, 1e-6, out=out_ic)
    torch.cuda.synchronize()
    reference = torch.nn.functional.rms_norm(x, [shape[-1]], weight, 1e-6)
    torch.testing.assert_close(out, reference, rtol=1e-2, atol=1e-2)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for _ in range(warmup):
        infini_rms_norm(x_ic, [shape[-1]], w_ic, 1e-6, out=out_ic)
    torch.cuda.synchronize()

    for index in range(iterations):
        starts[index].record()
        infini_rms_norm(x_ic, [shape[-1]], w_ic, 1e-6, out=out_ic)
        ends[index].record()
    torch.cuda.synchronize()

    elapsed = [starts[i].elapsed_time(ends[i]) for i in range(iterations)]
    mean_ms = sum(elapsed) / len(elapsed)
    row = {
        "case": name,
        "shape": str(shape),
        "mean_ms": round(mean_ms, 6),
        "median_ms": round(sorted(elapsed)[len(elapsed) // 2], 6),
        "min_ms": round(min(elapsed), 6),
        "gelem_s": round(x.numel() / mean_ms / 1e6, 3),
    }
    print(row)
    return row


def main() -> None:
    args = parse_args()
    print(f"infinicore={infinicore.__file__}")
    print(f"gpu={torch.cuda.get_device_name(0)}")
    print(f"max_threads_per_block={torch.cuda.get_device_properties(0).max_threads_per_block}")
    rows = [
        bench_case(name, shape, args.warmup, args.iterations)
        for name, shape in CASES
    ]
    if args.output:
        with open(args.output, "w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"csv={args.output}")


if __name__ == "__main__":
    main()
