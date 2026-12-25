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

gpu=()
[[ -n "${CONTAINER_GPU_FLAG}" ]] && gpu=(${CONTAINER_GPU_FLAG})

pretrained=()
[[ "${PRETRAINED}" == "1" ]] || pretrained=(--no-pretrained)

if [[ "${task}" == "simulate" ]]; then
    tag="${dataset}_${algo}_c${clients}_r${rounds}_s${seed}"
    record="${RESULTS_DIR}/${tag}.json"
    extra=()
    case "${algo}" in
        fedprox) extra+=(--proximal-mu "${PROXIMAL_MU}") ;;
        fedadam|fedyogi|fedadagrad) extra+=(--server-lr "${ADAPTIVE_SERVER_LR}") ;;
    esac
    cmd=("${CONTAINER_CMD}" run \
        ${gpu[@]+"${gpu[@]}"} "${binds[@]}" ${envs[@]+"${envs[@]}"} "${RIQA_SIF}" \
        -m riqa.simulate --algo "${algo}" --clients "${clients}" --rounds "${rounds}" \
        --seed "${seed}" --dataset "${dataset}" --local-epochs "${LOCAL_EPOCHS}" \
        --batch-size "${BATCH_SIZE}" --lr "${LR}" --record "${record}" \
        ${pretrained[@]+"${pretrained[@]}"} ${extra[@]+"${extra[@]}"})
else
    tag="central_${dataset}_s${seed}"
    outdir="${RESULTS_DIR}/${tag}"
    cmd=("${CONTAINER_CMD}" run \
        ${gpu[@]+"${gpu[@]}"} "${binds[@]}" ${envs[@]+"${envs[@]}"} "${RIQA_SIF}" \
        -m riqa.train --epochs "${EPOCHS}" --seed "${seed}" \
        --batch-size "${BATCH_SIZE}" --lr "${LR}" --model-dir "${outdir}" \
        ${pretrained[@]+"${pretrained[@]}"})
fi

echo "[run_one] ${tag}"
echo "[run_one] ${cmd[*]}"
[[ "${DRY_RUN:-0}" == "1" ]] && exit 0
exec "${cmd[@]}"
