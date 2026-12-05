#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}"
while [[ "${ROOT_DIR}" != "/" && ! -f "${ROOT_DIR}/xmake.lua" ]]; do
    ROOT_DIR="$(dirname "${ROOT_DIR}")"
done
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results}"
RECHECK_RESULTS_DIR="${RESULTS_DIR}/recheck_all"
TEST_SCRIPT="${ROOT_DIR}/test/infinicore/test_qwen3_8b_mlp_prefill.py"
TOKEN_COUNTS=(512 1024 2048 4096 8192 16384)
WARMUP=1
REPEATS=8
RECHECK_WARMUP=2
RECHECK_REPEATS=20
GPU_ID="${HYGON_GPU_ID:-2}"
GPU_WAIT_TIMEOUT_SECONDS="${GPU_WAIT_TIMEOUT_SECONDS:-1800}"
GPU_POLL_INTERVAL_SECONDS="${GPU_POLL_INTERVAL_SECONDS:-5}"

[[ -d "${ROOT_DIR}" && -f "${TEST_SCRIPT}" ]] || {
    echo "InfiniCore test script not found: ${TEST_SCRIPT}" >&2
    exit 1
}

# Non-interactive containers need the DTK and xmake environment explicitly.
[[ -f "${HOME}/.bashrc" ]] && source "${HOME}/.bashrc"
source /.myenv.sh
export XMAKE_ROOT=y
export PYTHONPATH="${ROOT_DIR}/python${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${HOME}/.infini/lib:${ROOT_DIR}/python/infinicore/lib:/opt/dtk/lib:/usr/local/lib/python3.10/dist-packages/torch/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

rm -rf "${RESULTS_DIR}"
mkdir -p "${RESULTS_DIR}" "${RECHECK_RESULTS_DIR}"

gpu_status() {
    hy-smi
}

gpu_utilization() {
    gpu_status | awk -v gpu_id="${GPU_ID}" '
        $1 == gpu_id {
            value = $7
            gsub(/%/, "", value)
            print value
            exit
        }
    '
}

gpu_memory_utilization() {
    gpu_status | awk -v gpu_id="${GPU_ID}" '
        $1 == gpu_id {
            value = $6
            gsub(/%/, "", value)
            print value
            exit
        }
    '
}

gpu_is_idle() {
    # hy-smi may report a platform-reserved VRAM pool even when an HCU is unused.
    # Use HCU utilization as the executable-idle condition and record VRAM separately.
    [[ "$(gpu_utilization)" == "0" ]]
}

record_gpu_status() {
    local label="$1"
    {
        printf '=== %s %s ===\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "${label}"
        gpu_status
    } | tee -a "${RESULTS_DIR}/gpu_wait.log"
}

wait_for_gpu_idle() {
    local label="$1"
    local deadline=$((SECONDS + GPU_WAIT_TIMEOUT_SECONDS))
    local utilization memory_utilization

    while ((SECONDS <= deadline)); do
        if gpu_is_idle; then
            return 0
        fi

        utilization="$(gpu_utilization)"
        memory_utilization="$(gpu_memory_utilization)"
        printf 'GPU %s is busy: HCU=%s%% VRAM=%s%%\n' \
            "${GPU_ID}" "${utilization}" "${memory_utilization}"
        record_gpu_status "waiting before ${label}"
        sleep "${GPU_POLL_INTERVAL_SECONDS}"
    done

    echo "Timed out waiting for GPU ${GPU_ID} to become idle" >&2
    return 1
}

run_benchmark() {
    local token_count="$1"
    local warmup="$2"
    local repeats="$3"
    local output_dir="$4"

    wait_for_gpu_idle "token_count_${token_count}"
    record_gpu_status "before token_count_${token_count}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python3 "${TEST_SCRIPT}" \
        --num-tokens "${token_count}" \
        --dtype bfloat16 \
        --bench \
        --warmup "${warmup}" \
        --repeats "${repeats}" \
        --device cuda:0 \
        --csv "${output_dir}/benchmark_bf16_${token_count}.csv" \
        --timings-csv "${output_dir}/timings_bf16_${token_count}.csv" \
        2>&1 | tee "${output_dir}/benchmark_bf16_${token_count}.log"
}

write_summary() {
    local output_dir="$1"
    local output="$2"

    {
        head -n 1 "${output_dir}/benchmark_bf16_${TOKEN_COUNTS[0]}.csv"
        for token_count in "${TOKEN_COUNTS[@]}"; do
            tail -n +2 "${output_dir}/benchmark_bf16_${token_count}.csv"
        done
    } > "${output}"
}

{
    printf 'date_shanghai=%s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
    printf 'git_commit=%s\n' "$(git -C "${ROOT_DIR}" rev-parse HEAD)"
    printf 'git_branch=%s\n' "$(git -C "${ROOT_DIR}" branch --show-current)"
    printf 'platform=Hygon BW1000 / gfx936\n'
    printf 'gpu_index=%s\n' "${GPU_ID}"
    printf 'python=%s\n' "$(python3 --version 2>&1)"
    printf 'torch=%s\n' "$(python3 -c 'import torch; print(torch.__version__)')"
    printf 'hip=%s\n' "$(hipconfig --version 2>/dev/null || echo unknown)"
    printf 'warmup=%s\n' "${WARMUP}"
    printf 'repeats=%s\n' "${REPEATS}"
    printf 'recheck_warmup=%s\n' "${RECHECK_WARMUP}"
    printf 'recheck_repeats=%s\n' "${RECHECK_REPEATS}"
    printf 'num_hidden_layers=36\n'
    printf 'token_counts=%s\n' "${TOKEN_COUNTS[*]}"
} | tee "${RESULTS_DIR}/environment.log"

printf '\n=== build and install infinicore_cpp_api ===\n'
xmake build -P "${ROOT_DIR}" infinicore_cpp_api 2>&1 | tee "${RESULTS_DIR}/build_cpp_api.log"
xmake install -P "${ROOT_DIR}" infinicore_cpp_api 2>&1 | tee "${RESULTS_DIR}/install_cpp_api.log"

printf '\n=== build and install _infinicore ===\n'
xmake build -P "${ROOT_DIR}" _infinicore 2>&1 | tee "${RESULTS_DIR}/build.log"
xmake install -P "${ROOT_DIR}" _infinicore 2>&1 | tee "${RESULTS_DIR}/install.log"

printf '\n=== BF16 prefill benchmarks ===\n'
for token_count in "${TOKEN_COUNTS[@]}"; do
    run_benchmark "${token_count}" "${WARMUP}" "${REPEATS}" "${RESULTS_DIR}"
done
write_summary "${RESULTS_DIR}" "${RESULTS_DIR}/benchmark_summary.csv"

printf '\n=== all-size rechecks ===\n'
for token_count in "${TOKEN_COUNTS[@]}"; do
    run_benchmark "${token_count}" "${RECHECK_WARMUP}" "${RECHECK_REPEATS}" "${RECHECK_RESULTS_DIR}"
done
write_summary "${RECHECK_RESULTS_DIR}" "${RECHECK_RESULTS_DIR}/benchmark_summary.csv"

printf '\nAll Hygon Qwen3-8B MLP benchmarks completed successfully.\n'
printf 'Results directory: %s\n' "${RESULTS_DIR}"
