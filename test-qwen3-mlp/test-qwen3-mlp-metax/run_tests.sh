#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results"
TEST_SCRIPT="${ROOT_DIR}/test/infinicore/test_qwen3_8b_mlp_prefill.py"
TOKEN_COUNTS=(512 1024 2048 4096 8192 16384)
WARMUP=1
REPEATS=8
GPU_IDLE_WAIT_SECONDS="${GPU_IDLE_WAIT_SECONDS:-1800}"
GPU_POLL_INTERVAL_SECONDS="${GPU_POLL_INTERVAL_SECONDS:-5}"

# The xmake profile references FISH_VERSION without defining it.
set +u
source /.myenv.sh
set -u

rm -rf "${RESULTS_DIR}"
mkdir -p "${RESULTS_DIR}"

gpu_status() {
    mx-smi
}

gpu_utilization() {
    local gpu_id="$1"
    gpu_status | awk -F'|' -v target="${gpu_id}" '
        {
            gsub(/^ +| +$/, "", $2)
            split($2, fields, " ")
        }
        fields[1] == target {
            split($5, fields, " ")
            print fields[1]
            exit
        }
    '
}

gpu_is_occupied() {
    local gpu_id="$1"
    gpu_status | awk -F'|' -v target="${gpu_id}" '
        /Process:/ { in_process_section = 1; next }
        in_process_section {
            gsub(/^ +| +$/, "", $2)
            split($2, fields, " ")
            if (fields[1] == target) { found = 1; exit }
        }
        END { exit found ? 0 : 1 }
    '
}

record_gpu_status() {
    local label="$1"
    {
        printf '=== %s %s ===\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${label}"
        gpu_status
    } | tee -a "${RESULTS_DIR}/gpu_wait.log"
}

select_idle_gpu() {
    local deadline=$((SECONDS + GPU_IDLE_WAIT_SECONDS))
    local gpu_ids gpu_id utilization

    while ((SECONDS <= deadline)); do
        gpu_ids="$(
            gpu_status | awk -F'|' '
                /^\| [0-9]+ +MetaX/ {
                    split($2, fields, " ")
                    print fields[1]
                }
            '
        )"

        for gpu_id in ${gpu_ids}; do
            if gpu_is_occupied "${gpu_id}"; then
                continue
            fi
            utilization="$(gpu_utilization "${gpu_id}")"
            if [[ "${utilization}" == "0%" ]]; then
                printf '%s\n' "${gpu_id}"
                return 0
            fi
        done

        record_gpu_status "waiting for an idle GPU"
        sleep "${GPU_POLL_INTERVAL_SECONDS}"
    done

    return 1
}

wait_for_gpu_idle() {
    local gpu_id="$1"
    local label="$2"
    local deadline=$((SECONDS + GPU_IDLE_WAIT_SECONDS))
    local utilization

    while ((SECONDS <= deadline)); do
        if ! gpu_is_occupied "${gpu_id}"; then
            utilization="$(gpu_utilization "${gpu_id}")"
            if [[ "${utilization}" == "0%" ]]; then
                return 0
            fi
        fi

        record_gpu_status "waiting for GPU ${gpu_id} before ${label}"
        sleep "${GPU_POLL_INTERVAL_SECONDS}"
    done

    return 1
}

{
    printf 'date_utc=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    printf 'date_shanghai=%s\n' "$(date -u -d '+8 hours' '+%Y-%m-%d %H:%M:%S +08:00')"
    printf 'git_commit=%s\n' "$(git -C "${ROOT_DIR}" rev-parse HEAD)"
    printf 'git_branch=%s\n' "$(git -C "${ROOT_DIR}" branch --show-current)"
    printf 'gpu=%s\n' "MetaX C550"
    printf 'python=%s\n' "$(python --version 2>&1)"
    printf 'torch=%s\n' "$(python -c 'import torch; print(torch.__version__)')"
    printf 'warmup=%s\n' "${WARMUP}"
    printf 'repeats=%s\n' "${REPEATS}"
    printf 'num_hidden_layers=36\n'
    printf 'token_counts=%s\n' "${TOKEN_COUNTS[*]}"
} | tee "${RESULTS_DIR}/environment.log"

printf '\n=== build _infinicore ===\n'
xmake build -P "${ROOT_DIR}" _infinicore 2>&1 | tee "${RESULTS_DIR}/build.log"

printf '\n=== install _infinicore ===\n'
xmake install -P "${ROOT_DIR}" _infinicore 2>&1 | tee "${RESULTS_DIR}/install.log"

printf '\n=== select an idle GPU ===\n'
GPU_ID="$(select_idle_gpu)"
printf 'selected_gpu=%s\n' "${GPU_ID}" | tee "${RESULTS_DIR}/gpu_selection.log"
record_gpu_status "selected GPU ${GPU_ID}"

printf '\n=== BF16 prefill benchmarks ===\n'
for token_count in "${TOKEN_COUNTS[@]}"; do
    wait_for_gpu_idle "${GPU_ID}" "token_count_${token_count}"
    record_gpu_status "before token_count_${token_count}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python "${TEST_SCRIPT}" \
        --num-tokens "${token_count}" \
        --dtype bfloat16 \
        --bench \
        --warmup "${WARMUP}" \
        --repeats "${REPEATS}" \
        --csv "${RESULTS_DIR}/benchmark_bf16_${token_count}.csv" \
        --timings-csv "${RESULTS_DIR}/timings_bf16_${token_count}.csv" \
        2>&1 | tee "${RESULTS_DIR}/benchmark_bf16_${token_count}.log"
done

{
    head -n 1 "${RESULTS_DIR}/benchmark_bf16_${TOKEN_COUNTS[0]}.csv"
    for token_count in "${TOKEN_COUNTS[@]}"; do
        tail -n +2 "${RESULTS_DIR}/benchmark_bf16_${token_count}.csv"
    done
} > "${RESULTS_DIR}/benchmark_summary.csv"

printf '\nAll benchmarks completed successfully.\n'
printf 'Results directory: %s\n' "${RESULTS_DIR}"
