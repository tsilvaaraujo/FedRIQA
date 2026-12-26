#!/usr/bin/env bash
set -euo pipefail

# Preprocess the RIQA datasets in-container (FOV crop + resize to PNG) and write
# scripts/conf/federation.json for the datasets processed. Run once after staging the
# raw data under DATA_ROOT, which is bind-mounted at /data. Expected layout (the dirs
# the datasets ship with; override any path with the env vars below):
#
#   DATA_ROOT/
#     eyePACS/train/**/*.jpeg                               (unzip the split zips first)
#     DeepDRiD/regular_fundus_images/regular-fundus-{training,validation}/
#         Images/**/<image_id>.jpg + regular-fundus-{training,validation}.csv
#     MSHF/AI-use/{train,test}/*.jpg + MSHF/MSHF_quality_scores.xlsx
#
# EyeQ labels come from the repo (data/eyeq/*.filtered.csv, bind-mounted at /project)
# and are filtered against the preprocessed pool. Processed PNGs land under
# DATA_ROOT/processed/. eyePACS ships as a single zip split into byte parts;
# concatenate and extract it once (the EyeQ images are globbed recursively, so the
# exact extracted subdirectory does not matter):
#   cd "$DATA_ROOT/eyePACS" && cat train.zip.0* > train.zip && unzip train.zip
#
# Usage: preprocess_datasets.sh [eyeq] [deepdrid] [mshf]   (default: all three)
#        --federation-only          only (re)write federation.json, skip processing

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPTS_DIR}/conf/cluster.conf"
source "${SCRIPTS_DIR}/lib/common.sh"

: "${DATA_ROOT:?set DATA_ROOT (host path holding eyePACS/ DeepDRiD/ MSHF/); see frontier.env}"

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
PROC="${PROC:-/data/processed}"

DEEPDRID_ROOT="${DEEPDRID_ROOT:-/data/DeepDRiD/regular_fundus_images}"
DEEPDRID_TRAIN_CSV="${DEEPDRID_TRAIN_CSV:-${DEEPDRID_ROOT}/regular-fundus-training/regular-fundus-training.csv}"
DEEPDRID_TEST_CSV="${DEEPDRID_TEST_CSV:-${DEEPDRID_ROOT}/regular-fundus-validation/regular-fundus-validation.csv}"
MSHF_XLSX="${MSHF_XLSX:-/data/MSHF/MSHF_quality_scores.xlsx}"

prep() {
    "${CONTAINER_CMD}" run -B "${PROJECT_DIR}:/project" -B "${DATA_ROOT}:/data" "${RIQA_SIF}" \
        -m riqa.preprocess "$@"
}

process_eyeq() {
    prep process --raw-dir "${EYEQ_RAW:-/data/eyePACS/train}" --out-dir "${PROC}/eyeq/images" \
        --pattern "${EYEQ_PATTERN:-*.jpeg}" --recursive --size "${SIZE}"
    for split in train test; do
        prep filter-csv --csv "/project/data/eyeq/Label_EyeQ_${split}.filtered.csv" \
            --images-dir "${PROC}/eyeq/images" --out "${PROC}/eyeq/Label_EyeQ_${split}.filtered.csv"
    done
}

process_deepdrid() {
    prep process --raw-dir "${DEEPDRID_ROOT}/regular-fundus-training/Images" \
        --out-dir "${PROC}/deepdrid/train" --pattern "${DEEPDRID_PATTERN:-*.jpg}" --recursive --size "${SIZE}"
    prep process --raw-dir "${DEEPDRID_ROOT}/regular-fundus-validation/Images" \
        --out-dir "${PROC}/deepdrid/test" --pattern "${DEEPDRID_PATTERN:-*.jpg}" --recursive --size "${SIZE}"
}

process_mshf() {
    for split in train test; do
        prep process --raw-dir "/data/MSHF/AI-use/${split}" --out-dir "${PROC}/mshf/images" \
            --pattern "${MSHF_PATTERN:-*.jpg}" --size "${SIZE}"
    done
}

entry_eyeq() {
    printf '{"dataset": "EyeQ", "train_csv": "%s/eyeq/Label_EyeQ_train.filtered.csv", "train_images_dir": "%s/eyeq/images", "test_csv": "%s/eyeq/Label_EyeQ_test.filtered.csv", "test_images_dir": "%s/eyeq/images"}' \
        "${PROC}" "${PROC}" "${PROC}" "${PROC}"
}
entry_deepdrid() {
    printf '{"dataset": "DeepDRiD", "attr_train_labels": "%s", "attr_train_images_dir": "%s/deepdrid/train", "attr_test_labels": "%s", "attr_test_images_dir": "%s/deepdrid/test"}' \
        "${DEEPDRID_TRAIN_CSV}" "${PROC}" "${DEEPDRID_TEST_CSV}" "${PROC}"
}
entry_mshf() {
    printf '{"dataset": "MSHF", "attr_train_labels": "%s", "attr_train_images_dir": "%s/mshf/images"}' \
        "${MSHF_XLSX}" "${PROC}"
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
