#!/usr/bin/env bash

set -euo pipefail

OBJECT_NAME="${1:?Usage: run_full_crm_pipeline.sh OBJECT_NAME INPUT_IMAGE GPU_ID PORT [Z_ROT_DEG]}"
INPUT_IMAGE="${2:?Missing input image}"
GPU_ID="${3:?Missing GPU ID}"
PORT="${4:?Missing master port}"
Z_ROT_DEG="${5:--90}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INFERENCE_SCRIPT="$REPO_ROOT/scripts/run_crm_inference.sh"
NEUS_SCRIPT="$REPO_ROOT/scripts/run_coarse3d_crm.sh"
EXTRACTED_DIR="$REPO_ROOT/Wonder3D/outputs/crm/$OBJECT_NAME/extracted"

if [[ ! "$OBJECT_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || \
   [[ "$OBJECT_NAME" == "." || "$OBJECT_NAME" == ".." ]]; then
    echo "ERROR: Invalid object name."
    exit 1
fi

if [[ ! -f "$INPUT_IMAGE" ]]; then
    echo "ERROR: Input image not found: $INPUT_IMAGE"
    exit 1
fi

INPUT_IMAGE="$(realpath "$INPUT_IMAGE")"

if [[ ! "$GPU_ID" =~ ^[0-9]+$ ]]; then
    echo "ERROR: GPU_ID must be a non-negative integer."
    exit 1
fi

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || \
   (( PORT < 1 || PORT > 65535 )); then
    echo "ERROR: PORT must be an integer between 1 and 65535."
    exit 1
fi

if [[ ! -x "$INFERENCE_SCRIPT" ]]; then
    echo "ERROR: CRM inference script is missing or not executable:"
    echo "$INFERENCE_SCRIPT"
    exit 1
fi

if [[ ! -x "$NEUS_SCRIPT" ]]; then
    echo "ERROR: NeuS script is missing or not executable:"
    echo "$NEUS_SCRIPT"
    exit 1
fi

echo "===== PIPELINE CONFIGURATION ====="
echo "Object:   $OBJECT_NAME"
echo "Input:    $INPUT_IMAGE"
echo "GPU ID:   $GPU_ID"
echo "Port:     $PORT"
echo "Rotation: $Z_ROT_DEG"

echo
echo "===== STAGE 1: CRM IMAGE-TO-3D ====="

"$INFERENCE_SCRIPT" "$OBJECT_NAME" "$INPUT_IMAGE" "$GPU_ID"

echo
echo "===== LOCATING GENERATED OBJ ====="

mapfile -t OBJ_FILES < <(find "$EXTRACTED_DIR" -type f -name '*.obj')

if [[ ${#OBJ_FILES[@]} -ne 1 ]]; then
    echo "ERROR: Expected exactly one generated OBJ."
    echo "Found: ${#OBJ_FILES[@]}"
    exit 1
fi

MESH_PATH="${OBJ_FILES[0]}"

echo "Generated mesh: $MESH_PATH"

echo
echo "===== STAGE 2: ORTHOGRAPHIC VIEWS AND NEUS ====="

"$NEUS_SCRIPT" "$OBJECT_NAME" "$GPU_ID" "$PORT" "$MESH_PATH" "$Z_ROT_DEG"

echo
echo "===== FULL CRM PIPELINE COMPLETED ====="
