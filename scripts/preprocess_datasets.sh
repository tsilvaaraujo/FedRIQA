#!/usr/bin/env bash
set -euo pipefail

# Preprocess the RIQA datasets in-container (FOV crop + resize to PNG) and write
# scripts/conf/federation.json for the datasets processed. Run once after staging the
# raw data under DATA_ROOT, which is bind-mounted at /data:
#
#   DATA_ROOT/
#     eyeq/raw/{train,test}/*.jpeg   eyeq/Label_EyeQ_{train,test}.csv
#     deepdrid/raw/{train,test}/*    deepdrid/{train,test}.csv
#     mshf/raw/*                     mshf/labels.xlsx
#
# Usage: preprocess_datasets.sh [eyeq] [deepdrid] [mshf]   (default: all three)
#        --federation-only          only (re)write federation.json, skip processing
# Per-dataset raw globs default to *.jpeg (EyeQ) / *.jpg (others); override with
# EYEQ_PATTERN / DEEPDRID_PATTERN / MSHF_PATTERN. Output size: PREPROCESS_SIZE (800).

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPTS_DIR}/conf/cluster.conf"
source "${SCRIPTS_DIR}/lib/common.sh"

: "${DATA_ROOT:?set DATA_ROOT (host path holding eyeq/ deepdrid/ mshf/); see frontier.env}"

process=1
datasets=()
for arg in "$@"; do
    case "${arg}" in
        --federation-only) process=0 ;;
        eyeq|deepdrid|mshf) datasets+=("${arg}") ;;
        *) echo "unknown argument: ${arg} (use eyeq, deepdrid, mshf or --federation-only)" >&2; exit 1 ;;
    esac
done
[[ ${#datasets[@]} -eq 0 ]] && datasets=(eyeq deepdrid mshf)

CONTAINER_CMD=""
[[ "${process}" == "1" ]] && CONTAINER_CMD="$(detect_container_cmd)"
SIZE="${PREPROCESS_SIZE:-800}"

prep() {
    "${CONTAINER_CMD}" run -B "${PROJECT_DIR}:/project" -B "${DATA_ROOT}:/data" "${RIQA_SIF}" \
        -m riqa.preprocess "$@"
}

process_eyeq() {
    for split in train test; do
        prep process --raw-dir "/data/eyeq/raw/${split}" --out-dir "/data/eyeq/${split}" \
            --pattern "${EYEQ_PATTERN:-*.jpeg}" --size "${SIZE}" \
            --csv "/data/eyeq/Label_EyeQ_${split}.csv" \
            --filtered-csv "/data/eyeq/Label_EyeQ_${split}.filtered.csv"
    done
}

process_deepdrid() {
    for split in train test; do
        prep process --raw-dir "/data/deepdrid/raw/${split}" --out-dir "/data/deepdrid/${split}" \
            --pattern "${DEEPDRID_PATTERN:-*.jpg}" --size "${SIZE}"
    done
}

process_mshf() {
    prep process --raw-dir "/data/mshf/raw" --out-dir "/data/mshf/images" \
        --pattern "${MSHF_PATTERN:-*.jpg}" --size "${SIZE}"
}

entry_eyeq() {
    printf '{"dataset": "EyeQ", "train_csv": "/data/eyeq/Label_EyeQ_train.filtered.csv", "train_images_dir": "/data/eyeq/train", "test_csv": "/data/eyeq/Label_EyeQ_test.filtered.csv", "test_images_dir": "/data/eyeq/test"}'
}
entry_deepdrid() {
    printf '{"dataset": "DeepDRiD", "attr_train_labels": "/data/deepdrid/train.csv", "attr_train_images_dir": "/data/deepdrid/train", "attr_test_labels": "/data/deepdrid/test.csv", "attr_test_images_dir": "/data/deepdrid/test"}'
}
entry_mshf() {
    printf '{"dataset": "MSHF", "attr_train_labels": "/data/mshf/labels.xlsx", "attr_train_images_dir": "/data/mshf/images"}'
}

entries=()
for d in "${datasets[@]}"; do
    [[ "${process}" == "1" ]] && "process_${d}"
    entries+=("$(entry_${d})")
done

fed="${SCRIPTS_DIR}/conf/federation.json"
{
    printf '[\n'
    for i in "${!entries[@]}"; do
        sep=","; [[ "${i}" -eq "$(( ${#entries[@]} - 1 ))" ]] && sep=""
        printf '  %s%s\n' "${entries[$i]}" "${sep}"
    done
    printf ']\n'
} > "${fed}"

echo "[preprocess] wrote ${fed} (${datasets[*]})"
