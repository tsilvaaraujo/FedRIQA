#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPTS_DIR}/conf/cluster.conf"
source "${SCRIPTS_DIR}/conf/experiments.conf"
source "${SCRIPTS_DIR}/lib/common.sh"

task="${1:?usage: run_one.sh task dataset algo clients rounds seed}"
dataset="${2:?}"
algo="${3:?}"
clients="${4:?}"
rounds="${5:?}"
seed="${6:?}"

CONTAINER_CMD="$(detect_container_cmd)"
mkdir -p "${RESULTS_DIR}"

binds=(-B "${PROJECT_DIR}:/project")
for b in ${DATA_BINDS}; do binds+=(-B "${b}"); done

envs=()
for kv in ${CONTAINER_ENV}; do envs+=(--env "${kv}"); done

# MIOpen's SQLite perf-db breaks on Lustre/NFS file locking (disk I/O error), so
# keep it on node-local storage, isolated per job task.
miopen_db="${MIOPEN_DB_ROOT:-/tmp}/miopen-${USER:-riqa}-${SLURM_JOB_ID:-$$}.${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "${miopen_db}"
binds+=(-B "${miopen_db}")
envs+=(--env "MIOPEN_USER_DB_PATH=${miopen_db}" --env "MIOPEN_CUSTOM_CACHE_DIR=${miopen_db}")

gpu=()
[[ -n "${CONTAINER_GPU_FLAG}" ]] && gpu=(${CONTAINER_GPU_FLAG})

pretrained=()
[[ "${PRETRAINED}" == "1" ]] || pretrained=(--no-pretrained)

amp=()
[[ "${AMP}" == "1" ]] && amp=(--amp)

recipe=(--round-schedule "${ROUND_SCHEDULE}" --round-warmup "${ROUND_WARMUP}")
cw=()
[[ "${CLASS_WEIGHTED}" == "1" ]] && cw=(--class-weighted)

inform=()
[[ "${INFORM_DECISION}" == "1" ]] && inform=(--attr-inform-decision)

local_bn=()
[[ "${LOCAL_BN_STATS}" == "1" ]] && local_bn=(--local-bn-stats)

recipe_tag() {
    local t=""
    [[ "${ROUND_SCHEDULE}" == "none" ]] || t="${t}_rs${ROUND_SCHEDULE}w${ROUND_WARMUP}"
    [[ "${CLASS_WEIGHTED}" == "1" ]] && t="${t}_cw"
    echo "${t}"
}

algo_extra() {
    case "${algo}" in
        fedprox) echo "--proximal-mu ${PROXIMAL_MU}" ;;
        fedadam) echo "--server-lr ${ADAPTIVE_SERVER_LR} --server-tau ${ADAPTIVE_SERVER_TAU}" ;;
    esac
}

if [[ "${task}" == "federation" ]]; then
    tag="fed_${algo}_r${rounds}_b${BATCH_SIZE}_lr${LR}_le${LOCAL_EPOCHS}_s${seed}"
    [[ "${AMP}" == "1" ]] && tag="${tag}_amp"
    [[ "${ABLATION}" == "none" ]] || tag="${tag}_${ABLATION//-/}"
    [[ "${WEIGHTING}" == "proportional" ]] || tag="${tag}_${WEIGHTING//-/}"
    [[ "${INFORM_DECISION}" == "1" ]] && tag="${tag}_attrinform"
    [[ "${ATTR_BACKBONE_LR_SCALE}" == "1" ]] || tag="${tag}_bblr${ATTR_BACKBONE_LR_SCALE}"
    [[ "${LOCAL_BN_STATS}" == "1" ]] && tag="${tag}_localbn"
    [[ "${ATTR_QUALITY_WEIGHT}" == "0" ]] || tag="${tag}_aq${ATTR_QUALITY_WEIGHT}"
    tag="${tag}$(recipe_tag)"
    record="${RESULTS_DIR}/${tag}.json"
    extra=($(algo_extra))
    cmd=("${CONTAINER_CMD}" run \
        ${gpu[@]+"${gpu[@]}"} "${binds[@]}" ${envs[@]+"${envs[@]}"} "${RIQA_SIF}" \
        -m riqa.simulate --federation "${FEDERATION_FILE}" --algo "${algo}" --rounds "${rounds}" \
        --seed "${seed}" --ablation "${ABLATION}" --weighting "${WEIGHTING}" \
        --attr-backbone-lr-scale "${ATTR_BACKBONE_LR_SCALE}" \
        --attr-quality-weight "${ATTR_QUALITY_WEIGHT}" \
        --num-gpus "${NUM_GPUS}" --local-epochs "${LOCAL_EPOCHS}" \
        --batch-size "${BATCH_SIZE}" --lr "${LR}" --record "${record}" \
        ${recipe[@]+"${recipe[@]}"} ${cw[@]+"${cw[@]}"} ${inform[@]+"${inform[@]}"} ${local_bn[@]+"${local_bn[@]}"} \
        ${amp[@]+"${amp[@]}"} ${pretrained[@]+"${pretrained[@]}"} ${extra[@]+"${extra[@]}"})
elif [[ "${task}" == "simulate" ]]; then
    tag="${dataset}_${algo}_c${clients}_r${rounds}_b${BATCH_SIZE}_lr${LR}_le${LOCAL_EPOCHS}_s${seed}"
    [[ "${AMP}" == "1" ]] && tag="${tag}_amp"
    tag="${tag}$(recipe_tag)"
    record="${RESULTS_DIR}/${tag}.json"
    extra=($(algo_extra))
    cmd=("${CONTAINER_CMD}" run \
        ${gpu[@]+"${gpu[@]}"} "${binds[@]}" ${envs[@]+"${envs[@]}"} "${RIQA_SIF}" \
        -m riqa.simulate --algo "${algo}" --clients "${clients}" --rounds "${rounds}" \
        --seed "${seed}" --dataset "${dataset}" --num-gpus "${NUM_GPUS}" --local-epochs "${LOCAL_EPOCHS}" \
        --batch-size "${BATCH_SIZE}" --lr "${LR}" --record "${record}" \
        ${recipe[@]+"${recipe[@]}"} ${cw[@]+"${cw[@]}"} \
        ${amp[@]+"${amp[@]}"} ${pretrained[@]+"${pretrained[@]}"} ${extra[@]+"${extra[@]}"})
else
    tag="central_${dataset}_b${BATCH_SIZE}_lr${LR}_s${seed}"
    [[ "${AMP}" == "1" ]] && tag="${tag}_amp"
    outdir="${RESULTS_DIR}/${tag}"
    nproc="${NUM_GPUS}"
    [[ "${nproc}" == "0" ]] && nproc=gpu   # match the federated default of all visible GPUs
    cmd=("${CONTAINER_CMD}" exec \
        ${gpu[@]+"${gpu[@]}"} "${binds[@]}" ${envs[@]+"${envs[@]}"} "${RIQA_SIF}" \
        torchrun --standalone --nproc_per_node="${nproc}" \
        -m riqa.train --epochs "${EPOCHS}" --seed "${seed}" \
        --train-csv "${EYEQ_TRAIN_CSV}" --train-images-dir "${EYEQ_TRAIN_IMAGES}" \
        --test-csv "${EYEQ_TEST_CSV}" --test-images-dir "${EYEQ_TEST_IMAGES}" \
        --batch-size "${BATCH_SIZE}" --lr "${LR}" --model-dir "${outdir}" \
        ${cw[@]+"${cw[@]}"} ${amp[@]+"${amp[@]}"} ${pretrained[@]+"${pretrained[@]}"})
fi

echo "[run_one] ${tag}"
echo "[run_one] ${cmd[*]}"
[[ "${DRY_RUN:-0}" == "1" ]] && exit 0
exec "${cmd[@]}"
