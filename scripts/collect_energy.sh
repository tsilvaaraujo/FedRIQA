#!/usr/bin/env bash
set -euo pipefail

# Join sacct's ConsumedEnergy with job_list.txt (by array task index) into
# RESULTS_DIR/energy_<jobid>.csv. Run it after the jobs complete: Slurm only
# finalises a step's energy when it ends.

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPTS_DIR}/conf/cluster.conf"

[[ $# -ge 1 ]] || { echo "usage: collect_energy.sh JOBID [JOBID ...]" >&2; exit 2; }
command -v sacct >/dev/null 2>&1 || { echo "ERROR: sacct not found (run on a Slurm login node)." >&2; exit 1; }

JOB_FILE="${SCRIPTS_DIR}/job_list.txt"
mkdir -p "${RESULTS_DIR}"
out="${RESULTS_DIR}/energy_$(IFS=_; echo "$*").csv"
echo "jobid,task,algo,rounds,seed,state,elapsed_s,energy_j,energy_kwh,avg_w" > "${out}"

config_for() {
    local line
    line="$([[ -s "${JOB_FILE}" ]] && sed -n "${1}p" "${JOB_FILE}")"
    if [[ -n "${line}" ]]; then
        IFS='|' read -r _ _ a _ r s <<< "${line}"
        echo "${a}|${r}|${s}"
    else
        echo "-|-|-"
    fi
}

for jid in "$@"; do
    while IFS='|' read -r rawid state elapsed energy; do
        # the allocation row <jid>_<task> holds node energy; skip its .batch/.extern substeps
        [[ "${rawid}" =~ ^[0-9]+_[0-9]+$ ]] || continue
        task="${rawid##*_}"
        IFS='|' read -r algo rounds seed <<< "$(config_for "${task}")"
        [[ "${energy}" =~ ^[0-9]+$ ]] || energy=0
        [[ "${elapsed}" =~ ^[0-9]+$ ]] || elapsed=0
        kwh=$(awk -v j="${energy}" 'BEGIN { printf "%.4f", j / 3.6e6 }')
        avgw=$(awk -v j="${energy}" -v s="${elapsed}" 'BEGIN { if (s > 0) printf "%.0f", j / s; else printf "NA" }')
        printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
            "${rawid}" "${task}" "${algo}" "${rounds}" "${seed}" "${state}" "${elapsed}" "${energy}" "${kwh}" "${avgw}" \
            >> "${out}"
    done < <(sacct -j "${jid}" --noheader --parsable2 \
                 --format=JobID,State,ElapsedRaw,ConsumedEnergyRaw)
done

echo "Wrote ${out}"
column -s, -t "${out}" 2>/dev/null || cat "${out}"
