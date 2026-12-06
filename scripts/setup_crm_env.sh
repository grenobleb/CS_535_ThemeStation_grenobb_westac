#!/usr/bin/env bash
#
# REVIEW  two blockers stop this env from running CRM, and both are pinned right here.
# (1) nerfacc==0.3.3 cannot import. Wonder3D/instant-nsr-pl/models/neus.py line 11 imports
#     OccGridEstimator, which exists only in 0.5.x -- the old 0.3.x OccupancyGrid calls are sitting
#     commented out just below it from that migration. The themestation env that produced every
#     checkpoint we have runs 0.5.2. Use that, and match pytorch-lightning to its 2.0.0 and
#     omegaconf to its 2.3.0; the NeuS code's 1.x-era hooks (training_epoch_end,
#     validation_step_end) are silently ignored under 2.0.0 and would start firing under 1.9, so a
#     CRM number from a <2 pin would not be comparable with the Wonder3D and InstantMesh runs.
# (2) xformers is omitted but hard-required. imagedream/ldm/modules/attention.py line 242 has a bare
#     `assert XFORMERS_IS_AVAILBLE` in BasicTransformerBlock.__init__ with no fallback, and run.py
#     reaches it (TwoStagePipeline -> instantiate_from_config -> openaimodel SpatialTransformer3D at
#     lines 696/764/835 -> BasicTransformerBlock3D, which inherits that __init__), so stage 1 dies
#     with "xformers is not available". crm-native-sdpa.patch only deletes the diffusers
#     enable_xformers call in model/archs/unet.py: despite the filename it substitutes no SDPA, and
#     MemoryEfficientCrossAttention.forward still calls xformers.ops.memory_efficient_attention at
#     lines 198 and 212. Either extend the patch to use F.scaled_dot_product_attention and drop the
#     assert, or pin an xformers built for torch 2.7.x -- note the current 0.0.36 requires
#     torch>=2.10 and would clobber our 2.7.1.
# Verified good, for the record: the pinned CRM commit resolves and the patch applies cleanly (its
# CRLF context matches the target), --inputdir/--outdir match run.py exactly and the trailing slash
# on --outdir is required by its string concatenation, and dropping kaolin, torch-scatter,
# pymeshlab, opencv-contrib and gradio is correct -- CRM imports none of them. Minor: crm_weights/
# is never read, since run.py pulls the three .pth files via hf_hub_download into the HF cache.
set -euo pipefail

ENV_NAME="crm"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: Conda was not found."
    exit 1
fi

if conda env list | grep -Eq "^[[:space:]]*${ENV_NAME}[[:space:]]"; then
    echo "ERROR: Conda environment '$ENV_NAME' already exists."
    echo "Remove it first if you want to recreate it."
    exit 1
fi

echo "Creating Conda environment..."
conda create -y -n "$ENV_NAME" python=3.10 pip

echo "Installing CUDA toolkit and system libraries..."
conda install -y -n "$ENV_NAME" -c nvidia cuda-toolkit=12.8
conda install -y -n "$ENV_NAME" -c conda-forge libxcrypt

echo "Installing PyTorch for CUDA 12.8..."
conda run -n "$ENV_NAME" python -m pip install \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0 torchvision==0.25.0

echo "Installing xFormers and MSLK..."
conda run -n "$ENV_NAME" python -m pip install \
    --index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://pypi.org/simple \
    "xformers==0.0.36" \
    "mslk==1.0.0"

echo "Installing CRM and NeuS Python dependencies..."
conda run -n "$ENV_NAME" python -m pip install \
    "setuptools<81" \
    "numpy<2" \
    "huggingface_hub==0.25.2" \
    "diffusers==0.24.0" \
    "transformers==4.27.1" \
    "einops==0.7.0" \
    "Pillow==10.1.0" \
    "open-clip-torch==2.7.0" \
    "opencv-python-headless==4.9.0.80" \
    rembg \
    onnxruntime \
    pygltflib \
    kiui \
    trimesh \
    xatlas \
    accelerate \
    wandb \
    absl-py \
    tqdm \
    rich \
    pandas \
    ninja \
    "pytorch-lightning==2.0.0" \
    "omegaconf==2.3.0" \
    "nerfacc==0.5.2" \
    matplotlib \
    imageio \
    imageio-ffmpeg \
    scipy \
    PyMCubes \
    pyransac3d \
    torch_efficient_distloss \
    tensorboard

echo "Building nvdiffrast for the RTX 5090..."
conda run -n "$ENV_NAME" bash -c '
    set -euo pipefail

    export CUDA_HOME="$CONDA_PREFIX"
    export PATH="$CONDA_PREFIX/bin:$PATH"
    export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
    export TORCH_CUDA_ARCH_LIST="12.0"

    python -m pip install --no-build-isolation \
        "git+https://github.com/NVlabs/nvdiffrast.git"
'

echo "Building tiny-cuda-nn for the RTX 5090..."
conda run -n "$ENV_NAME" bash -c '
    set -euo pipefail

    export CUDA_HOME="$CONDA_PREFIX"
    export PATH="$CONDA_PREFIX/bin:$PATH"
    export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
    export TCNN_CUDA_ARCHITECTURES="120"

    python -m pip install --no-build-isolation \
        "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
'

echo
echo "CRM and NeuS environment setup complete."
echo "Activate it with: conda activate $ENV_NAME"
