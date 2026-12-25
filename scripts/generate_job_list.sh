#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPTS_DIR}/conf/experiments.conf"

JOB_FILE="${SCRIPTS_DIR}/job_list.txt"
: > "${JOB_FILE}"

for task in ${TASKS}; do
    case "${task}" in
        federation)
            for algo in ${ALGOS}; do
                for rounds in ${ROUNDS}; do
                    for seed in ${SEEDS}; do
                        printf '%s|%s|%s|%s|%s|%s\n' \
                            "federation" "-" "${algo}" "-" "${rounds}" "${seed}" \
                            >> "${JOB_FILE}"
                    done
                done
            done
            ;;
        simulate)
            for dataset in ${DATASETS}; do
                for algo in ${ALGOS}; do
                    for clients in ${CLIENTS}; do
                        for rounds in ${ROUNDS}; do
                            for seed in ${SEEDS}; do
                                printf '%s|%s|%s|%s|%s|%s\n' \
                                    "simulate" "${dataset}" "${algo}" "${clients}" "${rounds}" "${seed}" \
                                    >> "${JOB_FILE}"
                            done
                        done
                    done
                done
            done
            ;;
        central)
            for dataset in ${DATASETS}; do
                for seed in ${SEEDS}; do
                    printf '%s|%s|%s|%s|%s|%s\n' \
                        "central" "${dataset}" "-" "-" "-" "${seed}" \
                        >> "${JOB_FILE}"
                done
            done
            ;;
        *)
            echo "ERROR: unknown task '${task}' (use federation, simulate or central)." >&2
            exit 1
            ;;
    esac
done

total=$(wc -l < "${JOB_FILE}" | tr -d ' ')
echo "Generated ${total} run(s) in ${JOB_FILE}"
awk -F'|' '{ n[$1]++ } END { for (t in n) printf "  %-10s %d run(s)\n", t, n[t] }' "${JOB_FILE}"
