set -euo pipefail

OBJ_FULL="${1:?Missing object name}"
GPU_ID="${2:?Missing GPU ID}"
PORT="${3:?Missing port}"
MESH_PATH="${4:?Missing mesh path}"
Z_ROT_DEG="${5:--90}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORTHO_OUT_DIR="$REPO_ROOT/Wonder3D/outputs/cropsize-192-cfg3.0-crm/$OBJ_FULL"
EXP_NAME="mesh-ortho-crm-$OBJ_FULL"

mkdir -p "$ORTHO_OUT_DIR"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$REPO_ROOT/scripts/instantmesh_ortho_views.py" \
    --mesh "$MESH_PATH" \
    --out-dir "$ORTHO_OUT_DIR" \
    --z-rotation-deg "$Z_ROT_DEG"

cd "$REPO_ROOT/Wonder3D/instant-nsr-pl"
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" launch.py \
    --config configs/neuralangelo-ortho-wmask.yaml \
    --gpu 0 \
    --train \
    dataset.root_dir="$ORTHO_OUT_DIR" \
    dataset.scene="$OBJ_FULL" \
    exp_root_dir="$REPO_ROOT/Wonder3D/instant-nsr-pl/exp" \
    name="$EXP_NAME" \
    tag="" \
    trainer.max_steps=5000
