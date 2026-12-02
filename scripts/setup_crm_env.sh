set -euo pipefail

if [ ! -d "CRM" ]; then
    git clone https://github.com/thu-ml/CRM.git CRM
fi
mkdir -p crm_weights

conda create -n crm python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate crm

pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://pytorch.org

pip install "setuptools<81" wheel ninja cython

pip install --no-build-isolation torch-scatter
pip install --no-build-isolation "git+https://github.com/NVIDIAGameWorks/kaolin.git"
pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast"

pip install -r CRM/requirements.txt

echo "CRM environment setup complete."
