#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_FILE="${SCRIPTS_DIR}/job_list.txt"

idx="${SLURM_ARRAY_TASK_ID:-${1:-}}"
[[ -n "${idx}" ]] || { echo "ERROR: no array index (SLURM_ARRAY_TASK_ID or argument)." >&2; exit 1; }

line="$(sed -n "${idx}p" "${JOB_FILE}")"
[[ -n "${line}" ]] || { echo "ERROR: no job at index ${idx} in ${JOB_FILE}." >&2; exit 1; }

IFS='|' read -r task dataset algo clients rounds seed <<< "${line}"
exec bash "${SCRIPTS_DIR}/run_one.sh" "${task}" "${dataset}" "${algo}" "${clients}" "${rounds}" "${seed}"
