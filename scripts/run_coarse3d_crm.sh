#!/usr/bin/env bash

set -euo pipefail

OBJ_FULL="${1:?Usage: run_coarse3d_crm.sh OBJECT_NAME GPU_ID PORT MESH_PATH [Z_ROT_DEG]}"
GPU_ID="${2:?Missing GPU ID}"
PORT="${3:?Missing master port}"
MESH_PATH="${4:?Missing mesh path}"
Z_ROT_DEG="${5:--90}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ORTHO_ROOT="$REPO_ROOT/Wonder3D/outputs/cropsize-192-cfg3.0-crm"
ORTHO_OUT_DIR="$ORTHO_ROOT/$OBJ_FULL"

NSR_DIR="$REPO_ROOT/Wonder3D/instant-nsr-pl"
EXP_ROOT="$NSR_DIR/exp"
EXP_NAME="mesh-ortho-crm-$OBJ_FULL"
EXP_DIR="$EXP_ROOT/$EXP_NAME"

if [[ ! "$OBJ_FULL" =~ ^[A-Za-z0-9._-]+$ ]] || \
   [[ "$OBJ_FULL" == "." || "$OBJ_FULL" == ".." ]]; then
    echo "ERROR: Invalid object name."
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: Conda was not found."
    exit 1
fi

if ! conda env list | grep -Eq '^[[:space:]]*crm[[:space:]]'; then
    echo "ERROR: Conda environment 'crm' was not found."
    exit 1
fi

if [[ ! -f "$MESH_PATH" ]]; then
    echo "ERROR: Mesh file not found: $MESH_PATH"
    exit 1
fi

MESH_PATH="$(realpath "$MESH_PATH")"

if [[ ! -f "$REPO_ROOT/scripts/instantmesh_ortho_views.py" ]]; then
    echo "ERROR: Orthographic renderer not found."
    exit 1
fi

if [[ ! -f "$NSR_DIR/launch.py" ]] || \
   [[ ! -f "$NSR_DIR/configs/neuralangelo-ortho-wmask.yaml" ]]; then
    echo "ERROR: NeuS launch script or configuration not found."
    exit 1
fi

if [[ -e "$ORTHO_OUT_DIR" ]]; then
    echo "ERROR: Orthographic output directory already exists:"
    echo "$ORTHO_OUT_DIR"
    exit 1
fi

if [[ -e "$EXP_DIR" ]]; then
    echo "ERROR: Experiment directory already exists:"
    echo "$EXP_DIR"
    exit 1
fi

echo "Generating CRM orthographic views..."
echo "Object: $OBJ_FULL"
echo "Mesh:   $MESH_PATH"

mkdir -p "$ORTHO_ROOT"

CUDA_VISIBLE_DEVICES="$GPU_ID" conda run --no-capture-output -n crm python \
    "$REPO_ROOT/scripts/instantmesh_ortho_views.py" \
    --obj "$MESH_PATH" \
    --out-dir "$ORTHO_OUT_DIR" \
    --z-rotation-deg "$Z_ROT_DEG"

echo
echo "Starting NeuS refinement..."

cd "$NSR_DIR"

CUDA_VISIBLE_DEVICES="$GPU_ID" conda run --no-capture-output -n crm python launch.py \
    --config configs/neuralangelo-ortho-wmask.yaml \
    --gpu 0 \
    --master_port "$PORT" \
    --exp_dir "$EXP_ROOT" \
    --train \
    dataset.root_dir="$ORTHO_ROOT" \
    dataset.scene="$OBJ_FULL" \
    name="$EXP_NAME" \
    trainer.max_steps=5000

echo
echo "CRM NeuS refinement completed."
echo "Orthographic views: $ORTHO_OUT_DIR"
echo "Experiment output:  $EXP_DIR"
