#!/usr/bin/env bash

set -euo pipefail

OBJECT_NAME="${1:?Usage: run_crm_inference.sh OBJECT_NAME INPUT_IMAGE [GPU_ID]}"
INPUT_IMAGE="${2:?Missing input image}"
GPU_ID="${3:-0}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRM_DIR="$REPO_ROOT/CRM"
CRM_OUT_DIR="$REPO_ROOT/Wonder3D/outputs/crm/$OBJECT_NAME"
EXTRACTED_DIR="$CRM_OUT_DIR/extracted"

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

if [[ ! -f "$CRM_DIR/run.py" ]]; then
    echo "ERROR: CRM source not found. Run setup_crm_source.sh first."
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: Conda was not found."
    exit 1
fi

if [[ -e "$CRM_OUT_DIR" ]]; then
    echo "ERROR: Output directory already exists:"
    echo "$CRM_OUT_DIR"
    echo "Move or remove it before running this object again."
    exit 1
fi

echo "Starting CRM inference..."
echo "Object: $OBJECT_NAME"
echo "Input:  $INPUT_IMAGE"

mkdir -p "$(dirname "$CRM_OUT_DIR")"

cd "$CRM_DIR"

CUDA_VISIBLE_DEVICES="$GPU_ID" conda run --no-capture-output -n crm python run.py \
    --inputdir "$INPUT_IMAGE" \
    --outdir "$CRM_OUT_DIR/"

ZIP_FILE="$CRM_OUT_DIR/output3d.zip"

if [[ ! -f "$ZIP_FILE" ]]; then
    echo "ERROR: CRM did not produce output3d.zip."
    exit 1
fi

mkdir -p "$EXTRACTED_DIR"

python3 - "$ZIP_FILE" "$EXTRACTED_DIR" <<'PY'
import pathlib
import sys
import zipfile

archive = pathlib.Path(sys.argv[1])
destination = pathlib.Path(sys.argv[2]).resolve()

with zipfile.ZipFile(archive) as z:
    for item in z.infolist():
        target = (destination / item.filename).resolve()
        if target != destination and destination not in target.parents:
            raise RuntimeError(f"Unsafe archive path: {item.filename}")
    z.extractall(destination)
PY

mapfile -t OBJ_FILES < <(find "$EXTRACTED_DIR" -type f -name '*.obj')
mapfile -t MTL_FILES < <(find "$EXTRACTED_DIR" -type f -name '*.mtl')
mapfile -t PNG_FILES < <(find "$EXTRACTED_DIR" -type f -name '*.png')

if [[ ${#OBJ_FILES[@]} -ne 1 || \
      ${#MTL_FILES[@]} -ne 1 || \
      ${#PNG_FILES[@]} -ne 1 ]]; then
    echo "ERROR: Expected exactly one OBJ, MTL, and PNG texture."
    echo "OBJ files: ${#OBJ_FILES[@]}"
    echo "MTL files: ${#MTL_FILES[@]}"
    echo "PNG files: ${#PNG_FILES[@]}"
    exit 1
fi

echo
echo "CRM inference completed successfully."
echo "Output directory: $CRM_OUT_DIR"
echo "Extracted mesh:   ${OBJ_FILES[0]}"
echo "Material file:    ${MTL_FILES[0]}"
echo "Texture file:     ${PNG_FILES[0]}"
