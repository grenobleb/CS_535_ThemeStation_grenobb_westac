# CS535 CRM Integration

## 1. Overview

This document describes the integration of **CRM (Convolutional Reconstruction Model)** into the CS535 ThemeStation project.

CRM generates a textured 3D mesh from a single input image. This integration adds CRM as another image-to-3D option alongside the existing InstantMesh workflow.

The CRM integration uses a separate Conda environment named `crm` to isolate its dependencies from the existing project environments.

## 2. Integration Pipeline

The implemented pipeline consists of six steps:

1. Accept an input image.
2. Run CRM image-to-3D inference.
3. Extract the generated OBJ mesh, MTL material, and texture.
4. Render six orthographic RGB and normal views.
5. Pass those views into the ThemeStation NeuS refitting pipeline.
6. Save the refined experiment output.

The existing orthographic renderer is reused:

`scripts/instantmesh_ortho_views.py`

The full pipeline is launched with:

`scripts/run_full_crm_pipeline.sh`

The existing InstantMesh workflow is not replaced or modified by this integration.

## 3. Repository Structure

Relevant files and directories:

```text
CS_535_ThemeStation/
├── CRM/                              # Pinned CRM source (Git ignored)
├── crm_weights/                      # CRM model weights directory
├── patches/
│   └── crm-native-sdpa.patch         # Native PyTorch attention patch
├── scripts/
│   ├── setup_crm_source.sh           # CRM source setup
│   ├── setup_crm_env.sh              # CRM Conda environment setup
│   ├── run_crm_inference.sh          # CRM image-to-3D stage
│   ├── run_coarse3d_crm.sh           # Orthographic rendering and NeuS
│   ├── run_full_crm_pipeline.sh      # Full pipeline wrapper
│   └── instantmesh_ortho_views.py    # Shared orthographic renderer
├── Wonder3D/
│   ├── outputs/
│   │   ├── crm/                      # CRM inference outputs
│   │   └── cropsize-192-cfg3.0-crm/  # CRM orthographic views
│   └── instant-nsr-pl/
│       └── exp/                      # NeuS experiment outputs
└── CS535_CMR_README.md
```

CRM source and generated outputs are not committed to the main repository. The source modification is maintained as a patch.

## 4. CRM Source Setup

### Source repository

Repository: https://github.com/thu-ml/CRM

Pinned commit:

`4964e36a593070a3045eb0f300935a771ff5c172`

Run from the project root:

```bash
./scripts/setup_crm_source.sh
```

The script:

1. Clones CRM if it is not already present.
2. Fetches the upstream repository.
3. Checks out the pinned commit.
4. Applies the native PyTorch SDPA patch.
5. Creates the `crm_weights/` directory.

### Native PyTorch SDPA modification

The original CRM implementation forces xformers memory-efficient attention by calling:

```python
self.unet.enable_xformers_memory_efficient_attention()
```

This call is removed so that Diffusers and PyTorch can use their default attention implementation, including native PyTorch SDPA.

The modification is stored in:

`patches/crm-native-sdpa.patch`

This avoids forcing an xformers dependency for the RTX 5090 environment.

## 5. CRM Environment Setup

CRM uses a separate Conda environment named `crm`.

### Target hardware and software

The environment is configured for an NVIDIA RTX 5090.

| Component | Version |
|---|---|
| Python | 3.10 |
| CUDA Toolkit | 12.8 |
| PyTorch | 2.7.1 |
| Torchvision | 0.22.1 |
| NumPy | Below 2.0 |
| CUDA architecture | 12.0 (Blackwell / sm_120) |

Run from the project root on the target GPU machine:

```bash
./scripts/setup_crm_env.sh
```

The script creates the Conda environment, installs PyTorch and the CRM/NeuS dependencies, and builds the CUDA extensions.

Activate the environment manually when needed:

```bash
conda activate crm
```

### Dependency notes

- `nvdiffrast` is built from source and requires the CUDA toolkit and `nvcc`.
- `tiny-cuda-nn` is built for CUDA architecture 12.0.
- `nerfacc` is installed at version 0.3.3 for the existing NeuS code.
- `xformers` is intentionally omitted in favor of native PyTorch attention.
- `huggingface_hub` is pinned to `0.25.2` for compatibility with CRM's Diffusers version.
- CRM model checkpoints are retrieved through Hugging Face during inference.

## 6. Running the Full Pipeline

Run commands from the project root.

### Command format

```bash
./scripts/run_full_crm_pipeline.sh OBJECT_NAME INPUT_IMAGE GPU_ID PORT [Z_ROT_DEG]
```

Arguments:

| Argument | Purpose |
|---|---|
| `OBJECT_NAME` | Name used for output directories and the NeuS experiment |
| `INPUT_IMAGE` | Input image path |
| `GPU_ID` | Physical GPU index to use |
| `PORT` | NeuS distributed master port |
| `Z_ROT_DEG` | Optional mesh Z rotation in degrees; defaults to `-90` |

Example:

```bash
./scripts/run_full_crm_pipeline.sh example examples/input.png 0 29500
```

The wrapper runs the following stages:

1. Calls `run_crm_inference.sh` to generate the textured mesh.
2. Locates the extracted OBJ file.
3. Calls `run_coarse3d_crm.sh` with the mesh, GPU ID, port, and rotation.
4. Renders the six orthographic views.
5. Launches NeuS refinement for 5000 training steps.

The selected GPU is exposed to each stage through `CUDA_VISIBLE_DEVICES`. NeuS receives `--gpu 0` because the selected physical GPU becomes device 0 inside the process.

## 7. Output Locations

For an object named `example`, the pipeline uses these locations:

| Output | Location |
|---|---|
| CRM inference archive | `Wonder3D/outputs/crm/example/output3d.zip` |
| Extracted mesh and texture | `Wonder3D/outputs/crm/example/extracted/` |
| Six orthographic views | `Wonder3D/outputs/cropsize-192-cfg3.0-crm/example/` |
| NeuS experiment | `Wonder3D/instant-nsr-pl/exp/mesh-ortho-crm-example/` |

The extracted OBJ, MTL, and texture should remain together so that the material references continue to resolve.

The orthographic renderer generates RGB and normal views for six directions: front, front-right, right, back, left, and front-left.

## 8. Rerunning an Object

The scripts intentionally prevent accidental overwriting of existing outputs.

- CRM inference stops if `Wonder3D/outputs/crm/OBJECT_NAME/` already exists.
- Orthographic rendering and NeuS stop if their corresponding output directories already exist.

To rerun an object, first move or remove the relevant previous output directories. Back up any results you want to keep.

Use a different object name when you want to preserve previous results.

