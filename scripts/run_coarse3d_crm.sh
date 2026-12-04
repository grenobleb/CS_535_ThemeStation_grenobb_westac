# REVIEW: this script has never run successfully, and neither has setup_crm_env.sh.
# As written it dies at the first command: there is no shebang (so /bin/sh, i.e. dash on Ubuntu,
# aborts on `set -o pipefail` at line 1), the file is not executable, PYTHON is never defined so
# `set -u` kills it with "PYTHON: unbound variable", and the renderer is passed --mesh when its
# argparse requires --obj. Past those, two real bugs remain: ORTHO_OUT_DIR already ends in
# $OBJ_FULL while dataset.scene=$OBJ_FULL is joined onto it again (datasets/ortho.py line 105), so
# the fit looks in .../crm/<obj>/<obj>/ instead of where the renderer wrote; and there is no
# "experiment dir already exists" guard, so a re-fit saves epoch=0-step=5000-v1.ckpt, which no
# consumer reads, silently pinning results to the first fit forever (see the stray -v1.ckpt under
# exp/mesh-ortho-instantmesh-owl_1/ckpts). Three arguments are inert: PORT is accepted but never
# passed to launch.py (--master_port stays at 29500), while exp_root_dir= and tag= are not config
# keys instant-nsr-pl reads, so OmegaConf's unstructured merge swallows them silently. In
# setup_crm_env.sh the pip --index-url is still https://pytorch.org, which serves HTML and 404s on
# /torch/ -- it must be https://download.pytorch.org/whl/cu128; kaolin and torch-scatter are
# installed unpinned from git where upstream pins them against torch 1.13.1+cu117 (kaolin is
# unlikely to build against 2.7.1), xformers is omitted though CRM's README requires it, and
# crm_weights/ is created but never populated from huggingface.co/Zhengyi/CRM. Largest of all,
# nothing here runs CRM: this script takes an already-built mesh and only does the ortho render
# plus the NeuS refit, so there is no image-to-mesh step and no way yet to produce a CRM asset.
# Deliberate and correct, for the record: torch 2.7.1 instead of upstream's 1.13.0+cu117 (1.13 has
# no sm_120 kernels and silently returns zeros on the 5090), and a separate conda env, since CRM
# pins diffusers==0.24.0 against ThemeStation's version.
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
