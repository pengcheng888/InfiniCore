#!/usr/bin/env bash

set -euo pipefail

# A teardown crash must not hang the run on a core dump.
ulimit -c 0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results"
TEST_SCRIPT="${ROOT_DIR}/test/infinicore/test_qwen3_8b_mlp_prefill.py"
TOKEN_COUNTS=(512 1024 2048 4096 8192 16384)
RECHECK_TOKEN_COUNTS=(512 8192)
WARMUP=1
REPEATS=8
RECHECK_WARMUP=2
RECHECK_REPEATS=20
GPU_ID="${MOORE_GPU_ID:-0}"
CASE_TIMEOUT_SECONDS="${CASE_TIMEOUT_SECONDS:-300}"

# Moore runtime needs MUSA + torch_musa + TVM-FFI libraries at import time.
export PYTHONPATH="${ROOT_DIR}/python${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${HOME}/.infini/lib:${ROOT_DIR}/python/infinicore/lib:/usr/local/musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

[[ -d "${ROOT_DIR}" && -f "${TEST_SCRIPT}" ]] || {
    echo "InfiniCore test script not found: ${TEST_SCRIPT}" >&2
    exit 1
}

rm -rf "${RESULTS_DIR}"
mkdir -p "${RESULTS_DIR}"

gpu_status() {
    mthreads-gmi
}

gpu_process_status() {
    mthreads-gmi -pm
}

record_gpu_status() {
    local label="$1"
    {
        printf '=== %s %s ===\n' \
            "$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S %Z')" "${label}"
        gpu_status
        printf '%s\n' '--- process monitor ---'
        gpu_process_status
    } | tee -a "${RESULTS_DIR}/gpu_status.log"
}

run_benchmark() {
    local token_count="$1"
    local warmup="$2"
    local repeats="$3"
    local prefix="$4"
    local csv_file="${RESULTS_DIR}/${prefix}benchmark_bf16_${token_count}.csv"
    local log_file="${RESULTS_DIR}/${prefix}benchmark_bf16_${token_count}.log"

    record_gpu_status "before ${prefix}token_count_${token_count}"

    local status=0
    MUSA_VISIBLE_DEVICES="${GPU_ID}" timeout "${CASE_TIMEOUT_SECONDS}" \
        python3 "${TEST_SCRIPT}" \
        --num-tokens "${token_count}" \
        --dtype bfloat16 \
        --device musa:0 \
        --bench \
        --warmup "${warmup}" \
        --repeats "${repeats}" \
        --csv "${csv_file}" \
        --timings-csv "${RESULTS_DIR}/${prefix}timings_bf16_${token_count}.csv" \
        2>&1 | tee "${log_file}" || status=$?
    printf '%s %s exit=%s\n' \
        "$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S %Z')" \
        "${prefix}token_count_${token_count}" "${status}" \
        | tee -a "${RESULTS_DIR}/exit_codes.log"

    if [[ ! -s "${csv_file}" ]] || ! grep -q "num_tokens" "${csv_file}"; then
        echo "Benchmark output missing or invalid: ${csv_file}" >&2
        return 1
    fi
    if (( status != 0 )); then
        echo "Warning: process exit=${status}, but CSV results are valid; continuing." >&2
    fi

    record_gpu_status "after ${prefix}token_count_${token_count}"
}

write_summary() {
    {
        head -n 1 "${RESULTS_DIR}/benchmark_bf16_${TOKEN_COUNTS[0]}.csv"
        for token_count in "${TOKEN_COUNTS[@]}"; do
            tail -n +2 "${RESULTS_DIR}/benchmark_bf16_${token_count}.csv"
        done
    } > "${RESULTS_DIR}/benchmark_summary.csv"
}

{
    printf 'date_shanghai=%s\n' "$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S %Z')"
    printf 'git_commit=%s\n' "$(git -C "${ROOT_DIR}" rev-parse HEAD)"
    printf 'git_branch=%s\n' "$(git -C "${ROOT_DIR}" branch --show-current)"
    printf 'git_dirty=%s\n' "$(git -C "${ROOT_DIR}" status --porcelain | tr '\n' ';')"
    printf 'platform=Moore Threads MTT S5000\n'
    printf 'gpu_index=%s\n' "${GPU_ID}"
    printf 'musa_visible_devices=%s\n' "${GPU_ID}"
    printf 'python=%s\n' "$(python3 --version 2>&1)"
    printf 'torch=%s\n' "$(python3 -c 'import torch; print(torch.__version__)')"
    printf 'torch_musa=%s\n' "$(python3 -c 'import torch_musa; print(torch_musa.__version__)')"
    printf 'warmup=%s\n' "${WARMUP}"
    printf 'repeats=%s\n' "${REPEATS}"
    printf 'recheck_warmup=%s\n' "${RECHECK_WARMUP}"
    printf 'recheck_repeats=%s\n' "${RECHECK_REPEATS}"
    printf 'num_hidden_layers=36\n'
    printf 'token_counts=%s\n' "${TOKEN_COUNTS[*]}"
} | tee "${RESULTS_DIR}/environment.log"

printf '\n=== build and install _infinicore ===\n'
xmake build -P "${ROOT_DIR}" _infinicore 2>&1 | tee "${RESULTS_DIR}/build.log"
xmake install -P "${ROOT_DIR}" _infinicore 2>&1 | tee "${RESULTS_DIR}/install.log"

printf '\n=== BF16 prefill benchmarks ===\n'
for token_count in "${TOKEN_COUNTS[@]}"; do
    run_benchmark "${token_count}" "${WARMUP}" "${REPEATS}" ""
done
write_summary

printf '\n=== stability rechecks ===\n'
for token_count in "${RECHECK_TOKEN_COUNTS[@]}"; do
    run_benchmark "${token_count}" "${RECHECK_WARMUP}" "${RECHECK_REPEATS}" "recheck_"
done

printf '\nAll Moore Qwen3-8B MLP benchmarks completed successfully.\n'
printf 'Results directory: %s\n' "${RESULTS_DIR}"
