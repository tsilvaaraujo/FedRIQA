# shellcheck shell=bash

backend_submit() {
    local account=()
    [[ -n "${B_ACCOUNT:-}" ]] && account=(--account="${B_ACCOUNT}")
    local qos=()
    [[ -n "${B_QOS:-}" ]] && qos=(--qos="${B_QOS}")
    sbatch --parsable \
        --job-name="${B_TAG}" \
        --partition="${B_PARTITION}" \
        ${account[@]+"${account[@]}"} \
        ${qos[@]+"${qos[@]}"} \
        --nodes="${B_NODES}" \
        --ntasks-per-node=1 \
        --time="${B_WALLTIME}" \
        --output="${B_LOG_DIR}/${B_TAG}-%j.out" \
        --error="${B_LOG_DIR}/${B_TAG}-%j.err" \
        --wrap="${B_CMD}"
}

backend_submit_array() {
    local account=()
    [[ -n "${B_ACCOUNT:-}" ]] && account=(--account="${B_ACCOUNT}")
    local qos=()
    [[ -n "${B_QOS:-}" ]] && qos=(--qos="${B_QOS}")
    sbatch --parsable \
        --job-name="${B_TAG}" \
        --partition="${B_PARTITION}" \
        ${account[@]+"${account[@]}"} \
        ${qos[@]+"${qos[@]}"} \
        --nodes="${B_NODES}" \
        --ntasks-per-node=1 \
        --time="${B_WALLTIME}" \
        --array="${B_ARRAY_SPEC}" \
        --output="${B_LOG_DIR}/${B_TAG}-%A_%a.out" \
        --error="${B_LOG_DIR}/${B_TAG}-%A_%a.err" \
        --wrap="bash '${SCRIPTS_DIR}/array_task.sh'"
}
