#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results"
TEST_SCRIPT="${ROOT_DIR}/test/infinicore/test_qwen3_8b_mlp_prefill.py"
TOKEN_COUNTS=(512 1024 2048 4096 8192 16384)
RECHECK_TOKEN_COUNTS=(512 4096)
WARMUP=1
REPEATS=8
RECHECK_WARMUP=2
RECHECK_REPEATS=20
GPU_ID=0

[[ -d "${ROOT_DIR}" && -f "${TEST_SCRIPT}" ]] || {
    echo "InfiniCore test script not found: ${TEST_SCRIPT}" >&2
    exit 1
}

rm -rf "${RESULTS_DIR}"
mkdir -p "${RESULTS_DIR}"

gpu_status() {
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv,noheader
}

gpu_memory_used() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU_ID}"
}

gpu_utilization() {
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "${GPU_ID}"
}

gpu_processes() {
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
}

record_gpu_status() {
    local label="$1"
    {
        printf '=== %s %s ===\n' \
            "$(date '+%Y-%m-%d %H:%M:%S %Z')" "${label}"
        gpu_status
        printf '%s\n' '--- compute processes ---'
        gpu_processes
    } | tee -a "${RESULTS_DIR}/gpu_status.log"
}

assert_gpu_idle() {
    local label="$1"
    local memory_used utilization
    local deadline=$((SECONDS + 300))

    while (( SECONDS <= deadline )); do
        memory_used="$(gpu_memory_used)"
        utilization="$(gpu_utilization)"

        if (( memory_used == 0 && utilization == 0 )); then
            record_gpu_status "before ${label}"
            return 0
        fi

        sleep 2
    done

    record_gpu_status "GPU did not become idle before ${label}"
    echo "GPU ${GPU_ID} did not become idle: memory_used=${memory_used} MiB, utilization=${utilization}%" >&2
    return 1
}

run_benchmark() {
    local token_count="$1"
    local warmup="$2"
    local repeats="$3"
    local prefix="$4"

    assert_gpu_idle "token_count_${token_count}"
    python3 "${TEST_SCRIPT}" \
        --num-tokens "${token_count}" \
        --dtype bfloat16 \
        --device "cuda:${GPU_ID}" \
        --bench \
        --warmup "${warmup}" \
        --repeats "${repeats}" \
        --csv "${RESULTS_DIR}/${prefix}benchmark_bf16_${token_count}.csv" \
        --timings-csv "${RESULTS_DIR}/${prefix}timings_bf16_${token_count}.csv" \
        2>&1 | tee "${RESULTS_DIR}/${prefix}benchmark_bf16_${token_count}.log"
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
    printf 'platform=NVIDIA A100-SXM4-80GB\n'
    printf 'gpu_index=%s\n' "${GPU_ID}"
    printf 'driver_version=%s\n' "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i "${GPU_ID}")"
    printf 'cuda_visible_devices_set=%s\n' "${CUDA_VISIBLE_DEVICES:+yes}"
    printf 'cutlass_home_inherited=%s\n' "${CUTLASS_HOME:-none}"
    printf 'python=%s\n' "$(python3 --version 2>&1)"
    printf 'torch=%s\n' "$(python3 -c 'import torch; print(torch.__version__)')"
    printf 'torch_cuda=%s\n' "$(python3 -c 'import torch; print(torch.version.cuda)')"
    printf 'warmup=%s\n' "${WARMUP}"
    printf 'repeats=%s\n' "${REPEATS}"
    printf 'recheck_warmup=%s\n' "${RECHECK_WARMUP}"
    printf 'recheck_repeats=%s\n' "${RECHECK_REPEATS}"
    printf 'num_hidden_layers=36\n'
    printf 'token_counts=%s\n' "${TOKEN_COUNTS[*]}"
} | tee "${RESULTS_DIR}/environment.log"

printf '\n=== build and install ===\n'
# Remove stale external CUTLASS paths so xmake uses third_party/cutlass in this repo.
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake build -P "${ROOT_DIR}" infinicore_cpp_api 2>&1 | tee "${RESULTS_DIR}/build_cpp_api.log"
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake install -P "${ROOT_DIR}" infinicore_cpp_api 2>&1 | tee "${RESULTS_DIR}/install_cpp_api.log"
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake build -P "${ROOT_DIR}" _infinicore 2>&1 | tee "${RESULTS_DIR}/build.log"
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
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

printf '\nAll NVIDIA Qwen3-8B MLP benchmarks completed successfully.\n'
printf 'Results directory: %s\n' "${RESULTS_DIR}"
