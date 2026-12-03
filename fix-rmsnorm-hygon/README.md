# RMSNorm records on Hygon BW1000

This directory records the Hygon BW1000 RMSNorm verification and the latest
vectorized warp-path implementation. Hygon uses the CUDA-compatible
`rms_norm::nvidia` implementation in InfiniCore.

## Files

- `0001-hygon-rmsnorm-dynamic-block.patch`
  Historical dynamic block-size fix.
- `bench_bw1000_rmsnorm.py`
  Standalone RMSNorm benchmark and correctness check.
- `bench_bw1000_rmsnorm.sh`
  BW1000 environment wrapper.
- `2026-11-27-hygon-bw1000-rmsnorm-summary.md`
  Historical dynamic-block analysis; its superseded raw data was removed.
- `0002-hygon-rmsnorm-vectorized.patch`
  BW1000 `dim=128` vectorized warp path.
- `2026-12-03-hygon-bw1000-rmsnorm-vectorized-summary.md`
  Vectorized-path analysis and performance report.
- `hygon-bw1000-rmsnorm-scalar-warp.csv/log`
  Scalar warp fast-path result and raw benchmark output.
- `hygon-bw1000-rmsnorm-vectorized.csv/log`
  BW1000 vectorized-path result and raw benchmark output.
- `hygon-bw1000-rmsnorm-vectorized-operator-test.log`
  Raw RMSNorm operator test output for the vectorized build.

## Usage

```bash
cd /workspace_v0.2.9/InfiniCore
bash fix-rmsnorm-hygon/bench_bw1000_rmsnorm.sh \
  --warmup 20 --iterations 100 \
  --output fix-rmsnorm-hygon/hygon-bw1000-rmsnorm-vectorized.csv
```

Run the InfiniCore RMSNorm operator test:

```bash
export PYTHONPATH="$PWD/python:$PYTHONPATH"
export LD_LIBRARY_PATH="$HOME/.infini/lib:$PWD/python/infinicore/lib:$LD_LIBRARY_PATH"
python3 test/infiniop/rms_norm.py --hygon
```

The benchmark loads libraries from `$HOME/.infini/lib` first so that benchmark
runs use the library version installed by `xmake install`.
