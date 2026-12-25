#!/usr/bin/env bash
set -euo pipefail

CPU_TORCH_INDEX="https://download.pytorch.org/whl/cpu"
CUDA_TORCH_INDEX="https://download.pytorch.org/whl/cu124"
ROCM_TORCH_INDEX="https://download.pytorch.org/whl/rocm7.0"

backend="cpu"
container_cmd=""

usage() {
    cat <<'EOF'
Usage: build_images.sh [--backend cpu|cuda|rocm] [--cmd TOOL]

  --backend   torch wheel backend (default: cpu)
                cpu   torch cpu wheel
                cuda  torch cu124 wheel (NVIDIA)
                rocm  torch rocm7.0 wheel (AMD, Frontier MI250X)
  --cmd       container tool (default: autodetect apptainer, then singularity)
  -h, --help  show this help

Run from the directory holding riqa.def (singularity/).
Needs Apptainer >= 1.2 or SingularityCE >= 3.11 for build-arg templating.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend) backend="$2"; shift 2 ;;
        --cmd) container_cmd="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

case "$backend" in
    cpu) torch_index="$CPU_TORCH_INDEX" ;;
    cuda) torch_index="$CUDA_TORCH_INDEX" ;;
    rocm) torch_index="$ROCM_TORCH_INDEX" ;;
    *) echo "unknown backend: $backend (use cpu, cuda or rocm)" >&2; exit 1 ;;
esac

if [[ -z "$container_cmd" ]]; then
    if command -v apptainer >/dev/null 2>&1; then
        container_cmd="apptainer"
    elif command -v singularity >/dev/null 2>&1; then
        container_cmd="singularity"
    else
        echo "neither apptainer nor singularity found on PATH" >&2
        exit 1
    fi
fi

echo "building riqa.sif (backend=${backend}) with ${container_cmd}"
"$container_cmd" build --fakeroot \
    --build-arg "TORCH_INDEX=${torch_index}" \
    riqa.sif riqa.def
