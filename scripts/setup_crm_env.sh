#!/usr/bin/env bash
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
