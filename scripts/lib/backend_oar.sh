# shellcheck shell=bash

backend_submit() {
    local jobtype=()
    [[ -n "${OAR_JOB_TYPE:-}" ]] && jobtype=(-t "${OAR_JOB_TYPE}")
    local out
    out="$(oarsub \
        -q "${OAR_QUEUE}" \
        -p "cluster='${B_PARTITION}'" \
        -l "host=${B_NODES},walltime=${B_WALLTIME}" \
        -n "${B_TAG}" \
        -O "${B_LOG_DIR}/${B_TAG}.%jobid%.out" \
        -E "${B_LOG_DIR}/${B_TAG}.%jobid%.err" \
        ${jobtype[@]+"${jobtype[@]}"} \
        "${B_CMD}")"
    printf '%s\n' "${out}" | parse_oar_job_id
}

backend_submit_array() {
    local jobtype=()
    [[ -n "${OAR_JOB_TYPE:-}" ]] && jobtype=(-t "${OAR_JOB_TYPE}")
    local out
    out="$(oarsub \
        -q "${OAR_QUEUE}" \
        -p "cluster='${B_PARTITION}'" \
        -l "host=${B_NODES},walltime=${B_WALLTIME}" \
        -n "${B_TAG}" \
        -O "${B_LOG_DIR}/${B_TAG}.%jobid%.out" \
        -E "${B_LOG_DIR}/${B_TAG}.%jobid%.err" \
        ${jobtype[@]+"${jobtype[@]}"} \
        --array-param-file "${B_ARRAY_PARAMFILE}" \
        "bash '${SCRIPTS_DIR}/array_task.sh'")"
    printf '%s\n' "${out}" | parse_oar_job_id
}
