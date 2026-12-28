#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
Usage: submit.sh [options]

  --scheduler slurm|oar   backend (default from cluster.conf)
  --partition NAME        Slurm partition / OAR cluster
  --account NAME          Slurm account (Frontier)
  --qos NAME              Slurm QOS (e.g. develop)
  --walltime T            walltime per run (HH:MM:SS)
  --nodes N               nodes per run (default 1; a simulation is single node)
  --when day|night        OAR job type constraint
  --array                 submit the range as one job array (default)
  --no-array              submit each run as an independent job
  --throttle N            max array tasks at once, Slurm only (default 4)
  --from N                skip the first N runs
  --limit K               submit at most K runs
  --reuse                 reuse the existing job_list.txt instead of regenerating
  --dry-run               print the plan and commands without submitting
  -h, --help              show this help
EOF
}

ARRAY_MODE=1; THROTTLE=4; FROM=0; LIMIT=0; REUSE=0; DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --scheduler) export SCHEDULER="$2"; shift 2 ;;
        --partition) export PARTITION="$2"; shift 2 ;;
        --account)   export ACCOUNT="$2"; shift 2 ;;
        --qos)       export QOS="$2"; shift 2 ;;
        --walltime)  export WALLTIME="$2"; shift 2 ;;
        --nodes)     export NODES="$2"; shift 2 ;;
        --when)      export OAR_JOB_TYPE="$2"; shift 2 ;;
        --array)     ARRAY_MODE=1; shift ;;
        --no-array)  ARRAY_MODE=0; shift ;;
        --throttle)  THROTTLE="$2"; shift 2 ;;
        --from)      FROM="$2"; shift 2 ;;
        --limit)     LIMIT="$2"; shift 2 ;;
        --reuse)     REUSE=1; shift ;;
        --dry-run)   DRY_RUN=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

source "${SCRIPTS_DIR}/conf/cluster.conf"
source "${SCRIPTS_DIR}/conf/experiments.conf"
source "${SCRIPTS_DIR}/lib/common.sh"
source "${SCRIPTS_DIR}/lib/backend_${SCHEDULER}.sh"

JOB_FILE="${SCRIPTS_DIR}/job_list.txt"
LOG_DIR="${SCRIPTS_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Regenerate by default so a changed ALGOS/SEEDS/ROUNDS always takes effect; the
# list is a pure, cheap function of experiments.conf. --reuse keeps an existing one.
if [[ "${REUSE}" != "1" || ! -s "${JOB_FILE}" ]]; then
    bash "${SCRIPTS_DIR}/generate_job_list.sh"
fi
[[ -s "${JOB_FILE}" ]] || { echo "ERROR: ${JOB_FILE} is empty." >&2; exit 1; }

total=$(wc -l < "${JOB_FILE}" | tr -d ' ')
read -r START END < <(selected_range "${total}" "${FROM}" "${LIMIT}")
[[ -n "${START:-}" && -n "${END:-}" ]] || { echo "ERROR: no runs selected." >&2; exit 1; }

echo "FedRIQA cluster sweep"
echo "   scheduler = ${SCHEDULER}"
echo "   partition = ${PARTITION}"
echo "   account   = ${ACCOUNT:-none}"
echo "   qos       = ${QOS:-none}"
echo "   nodes/run = ${NODES}"
echo "   walltime  = ${WALLTIME}"
echo "   sif       = ${RIQA_SIF}"
echo "   runs      = ${START}..${END} of ${total}"
echo "   mode      = $([[ ${ARRAY_MODE} == 1 ]] && echo "array (throttle ${THROTTLE})" || echo "per-run")"

B_WALLTIME="${WALLTIME}"; B_NODES="${NODES}"; B_PARTITION="${PARTITION}"
B_ACCOUNT="${ACCOUNT}"; B_QOS="${QOS}"; B_LOG_DIR="${LOG_DIR}"
export SCRIPTS_DIR B_WALLTIME B_NODES B_PARTITION B_ACCOUNT B_QOS B_LOG_DIR

if [[ "${ARRAY_MODE}" == "1" ]]; then
    B_TAG="${JOB_NAME}-array"
    if [[ "${SCHEDULER}" == "slurm" ]]; then
        B_ARRAY_SPEC="${START}-${END}%${THROTTLE}"
        export B_TAG B_ARRAY_SPEC
        echo "   array     = ${B_ARRAY_SPEC}"
    else
        B_ARRAY_PARAMFILE="${SCRIPTS_DIR}/array_params.txt"
        seq "${START}" "${END}" > "${B_ARRAY_PARAMFILE}"
        export B_TAG B_ARRAY_PARAMFILE
        echo "   array     = ${START}..${END} via ${B_ARRAY_PARAMFILE}"
    fi
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[dry-run] would submit one ${SCHEDULER} array for runs ${START}..${END}"
        exit 0
    fi
    job_id="$(backend_submit_array)"
    [[ -n "${job_id}" ]] || { echo "ERROR: array submit failed." >&2; exit 1; }
    echo "Submitted array -> ${job_id}"
    echo "When it finishes: bash '${SCRIPTS_DIR}/collect_energy.sh' ${job_id}"
    exit 0
fi

submitted=0
job_ids=""
for idx in $(seq "${START}" "${END}"); do
    B_TAG="${JOB_NAME}-run${idx}"
    B_CMD="bash '${SCRIPTS_DIR}/array_task.sh' ${idx}"
    export B_TAG B_CMD
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[dry-run] run ${idx}: $(sed -n "${idx}p" "${JOB_FILE}")"
        continue
    fi
    job_id="$(backend_submit)"
    [[ -n "${job_id}" ]] || { echo "ERROR: submit failed for run ${idx}." >&2; exit 1; }
    echo "-- run ${idx}: $(sed -n "${idx}p" "${JOB_FILE}") -> ${job_id}"
    submitted=$((submitted + 1))
    job_ids="${job_ids} ${job_id}"
done
echo "${submitted} run(s) submitted."
[[ -n "${job_ids}" ]] && echo "When they finish: bash '${SCRIPTS_DIR}/collect_energy.sh'${job_ids}"
