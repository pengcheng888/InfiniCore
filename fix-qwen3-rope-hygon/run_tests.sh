#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results"
GPU_ID="${HYGON_GPU_ID:-2}"
TOKEN_COUNTS=(512 1024 2048 4096 8192 16384)
RECHECK_TOKEN_COUNTS=(512 4096)
WARMUP=5
REPEATS=50

set +u
source ~/.bashrc
source /.myenv.sh
set -u
export XMAKE_ROOT=y
export PYTHONPATH="${ROOT_DIR}/python${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${ROOT_DIR}/python/infinicore/lib:${HOME}/.infini/lib:/opt/dtk/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p "${RESULTS_DIR}"

{
  printf 'date_shanghai=%s\n' "$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S %Z')"
  printf 'git_commit=%s\n' "$(git -C "${ROOT_DIR}" rev-parse HEAD)"
  printf 'git_branch=%s\n' "$(git -C "${ROOT_DIR}" branch --show-current)"
  printf 'gpu_id_physical=%s\n' "${GPU_ID}"
  printf 'warmup=%s\n' "${WARMUP}"
  printf 'repeats=%s\n' "${REPEATS}"
  printf 'token_counts=%s\n' "${TOKEN_COUNTS[*]}"
  printf 'q_heads=32\n'
  printf 'kv_heads=8\n'
  printf 'head_dim=128\n'
  printf 'algo=GPT_NEOX\n'
} | tee "${RESULTS_DIR}/environment.log"

cd "${ROOT_DIR}"
xmake build -y infinicore_cpp_api
xmake install -y infinicore_cpp_api
xmake build -y _infinicore
xmake install -y _infinicore

python3 test/infinicore/ops/rope.py --hygon \
  2>&1 | tee "${RESULTS_DIR}/rope_operator_tests.log"

for token_count in "${TOKEN_COUNTS[@]}"; do
  python3 "${SCRIPT_DIR}/bench_direct_rope.py" \
    --num-tokens "${token_count}" --device cuda:0 \
    --warmup "${WARMUP}" --repeats "${REPEATS}" --label optimized \
    --csv "${RESULTS_DIR}/optimized_rope_bf16_${token_count}.csv" \
    --timings-csv "${RESULTS_DIR}/optimized_timings_bf16_${token_count}.csv"
done

for token_count in "${RECHECK_TOKEN_COUNTS[@]}"; do
  python3 "${SCRIPT_DIR}/bench_direct_rope.py" \
    --num-tokens "${token_count}" --device cuda:0 \
    --warmup 10 --repeats 100 --label optimized-recheck \
    --csv "${RESULTS_DIR}/recheck_rope_bf16_${token_count}.csv" \
    --timings-csv "${RESULTS_DIR}/recheck_timings_bf16_${token_count}.csv"
done

echo "Results directory: ${RESULTS_DIR}"
