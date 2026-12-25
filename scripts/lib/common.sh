# shellcheck shell=bash

detect_container_cmd() {
    if [[ -n "${CONTAINER_MODULE:-}" ]] && command -v module >/dev/null 2>&1; then
        module load "${CONTAINER_MODULE}" >/dev/null 2>&1 || true
    fi
    if [[ -n "${CONTAINER_CMD:-}" ]]; then
        echo "${CONTAINER_CMD}"
        return 0
    fi
    if command -v apptainer >/dev/null 2>&1; then
        echo "apptainer"
    elif command -v singularity >/dev/null 2>&1; then
        echo "singularity"
    else
        echo "ERROR: no apptainer/singularity runtime found on $(hostname)." >&2
        return 1
    fi
}

parse_oar_job_id() {
    grep -oE 'OAR_JOB_ID=[0-9]+' | head -n1 | cut -d= -f2
}

selected_range() {
    local total="$1" from="$2" limit="$3"
    local start=$((from + 1))
    local end="${total}"
    if (( limit > 0 )); then
        end=$((start + limit - 1))
        (( end > total )) && end="${total}"
    fi
    (( start <= end )) || { echo "ERROR: empty run range (start=${start}, end=${end})." >&2; return 1; }
    echo "${start} ${end}"
}
