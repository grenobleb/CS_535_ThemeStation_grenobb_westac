> **The [project README](../CS535_README.md) is now canonical and contains all of this content; this file is kept for reference only.**

# Reproducing this work

> Every environment requirement and reproduction blocker from the milestone write-ups, in the order you will hit them. Back to the [project README](../CS535_README.md). Each item ends with a link to the milestone section holding the full evidence. Hardware assumed: RTX 5090 Laptop, 24 GB, `sm_120` (Blackwell), Ubuntu 24.04.

## 0. Which Python are you running

Bare `python` on this machine is `/home/aubuntu/.pyenv/versions/3.9.18/bin/python`, **not** this project's interpreter. Never trust it. Activate the env every time, with the env `bin` first on `PATH`:

```bash
source /home/aubuntu/miniforge3/etc/profile.d/conda.sh && conda activate themestation && export PATH="$CONDA_PREFIX/bin:$PATH"
```

`$CONDA_PREFIX/bin` must be **first** on `PATH`: nerfacc JIT-compiles CUDA against the first `nvcc` it finds, and `/usr/bin/nvcc` (Ubuntu's CUDA 12.0) rejects `sm_120`. Same trap for `pip`: `conda create -n themestation python==3.10` yields an env with no `pip`, and `pip` on `PATH` was pyenv's 3.9 (2.3 GB of `cp39` torch into the wrong interpreter). `conda install -y pip` first, and always `python -m pip`.
([Milestone 1, Blocker 3 items 1 and 3](milestones/01-baseline-original-experiment.md#blocker-3--environment-traps-that-have-nothing-to-do-with-themestation); [Milestone 6, Environment notes](milestones/06-instantmesh-priors.md#environment-notes))

## 1. The PyTorch that silently returns zeros

On `sm_120`, the pinned `torch==1.13.1+cu117` (ThemeStation) and InstantMesh's pinned `torch 2.1.0+cu121` have **no `sm_120` kernels**. PyTorch warns but does not raise: `torch.randn(..., device='cuda')` returns **zeros**, every kernel is a no-op, and the pipeline appears to run and emits nothing. Use **torch 2.7.1+cu128** (2.7.0 is the first with `sm_120` wheels) and check before anything else:

```bash
python -c "import torch;al=torch.cuda.get_arch_list();s=torch.randn(1000,1000,device='cuda').sum().item();assert 'sm_120' in al and abs(s)>1.0,(al,s);print('OK',s)"
```

A good torch reports `sm_120` in the arch list and a non-zero sum (the 1000x1000 matmul check returned `16493.4`). Do this in **both** the `themestation` and `instantmesh` envs.
([Milestone 1, Blocker 1](milestones/01-baseline-original-experiment.md#blocker-1--the-pinned-pytorch-silently-computes-garbage-on-this-gpu); [Milestone 3, install recipe](milestones/03-instantmesh-standalone.md#the-install-recipe-cannot-be-followed-as-written))

## 2. The `themestation` env

Pin changes versus `requirements.txt`:

| `requirements.txt` | used instead | reason |
|---|---|---|
| `torch==1.13.1+cu117` | `torch==2.7.1+cu128` | no `sm_120` kernels |
| `torchvision==0.14.1` | `torchvision==0.22.1+cu128` | match torch |
| `triton==2.1.0` | `triton==3.3.1` | torch 2.7.1 needs it |
| `xformers==0.0.16` | **removed** | hard-aborts on Blackwell; also set `enable_xformers_memory_efficient_attention: false` in the Wonder3D yaml |
| `numpy` (2.x) | `numpy<2` (1.26.4) | `np.Inf` gone in 2.0 |
| `opencv-python` | `<4.10` (and `-headless`) | OpenCV 5 needs `numpy>=2` |
| `libigl` | `==2.5.1` | 2.6 dropped functions `threestudio/utils/ops.py:7` uses |
| `huggingface_hub` | `==0.25.2` | `diffusers==0.19.3` imports `cached_download` |
| (unpinned) | `setuptools<81` | restores `pkg_resources` |

Other install traps, none of which produces an obvious error:

- `python==3.10` means exactly 3.10.0, whose `Python.h` includes `<crypt.h>` (absent on Ubuntu 24.04): `conda install -y -c conda-forge libxcrypt`, or pin `python=3.10` (single `=`).
- `pip install -r requirements.txt` cannot work as one command: the `git+` entries (nvdiffrast) fail at metadata and abort every package. Install them separately, after torch, with `--no-build-isolation`.
- Six shell scripts end with a bare `\` and no trailing newline (`scripts/run_{coarse3d_video,optimization,optimization_resume,render_init_images}.sh`, `dreambooth/scripts/run_train_{init,reference}.sh`); threestudio dies with `unexpected keyword argument '\'`. Append a newline.
- `.gitignore` carries `*.sh`, so new scripts are silently ignored (for example `scripts/run_coarse3d_instantmesh.sh`, at `.gitignore:269`): commit with `git add -f <script>`.

The full command sequence, from a clean machine to a first run:

```bash
conda create -n themestation python=3.10          # single '=' avoids Python 3.10.0
conda activate themestation
conda install -y pip
conda install -y -c conda-forge libxcrypt         # provides crypt.h
conda install -y -c nvidia cuda-toolkit=12.8      # nvcc that can target sm_120

export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}
export TORCH_CUDA_ARCH_LIST="12.0"

python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.1 torchvision==0.22.1
python -m pip install "setuptools<81"
# requirements.txt minus the torch/torchvision/xformers/triton lines and minus the git+ lines:
python -m pip install -r requirements-blackwell.txt
python -m pip install "numpy<2" "opencv-python<4.10" "opencv-python-headless<4.10" \
    "libigl==2.5.1" "huggingface_hub==0.25.2" onnxruntime
python -m pip install --no-build-isolation \
    "git+https://github.com/openai/CLIP.git" \
    "git+https://github.com/ashawkey/envlight.git" \
    "git+https://github.com/NVlabs/nvdiffrast.git"
git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git
TCNN_CUDA_ARCHITECTURES=120 MAX_JOBS=8 \
    python -m pip install --no-build-isolation ./tiny-cuda-nn/bindings/torch
```

([Milestone 1, dependency pins and exact commands](milestones/01-baseline-original-experiment.md#dependency-pins-that-had-to-change))

## 3. The nerfacc CUDA include fix (required for any fresh coarse-3D fit)

nerfacc and tiny-cuda-nn JIT-compile at import. Two things must both be true:

1. `$CONDA_PREFIX/bin` is first on `PATH` (section 0), so the in-env `nvcc` 12.8 is used, not `/usr/bin/nvcc`.
2. The CUDA include path is visible to the **host C++ compiler**:

```bash
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
```

**`CUDA_HOME` alone is NOT sufficient.** It was tested and still fails with `fatal error: cuda_runtime_api.h: No such file or directory` (preceded by `ImportError: cannot import name 'csrc' from 'nerfacc'`). The header lives in `$CONDA_PREFIX/targets/x86_64-linux/include/`, not `$CONDA_PREFIX/include/` where torch looks. It looks like an nvcc problem but is a host-compiler one. Setting `PYTHON=` alone is not enough either.

It was latent for days: a cached `~/.cache/torch_extensions` build (`nerfacc_cuda.so`, dated Nov 30) hid it, so it only bites a fresh fit on a clean checkout or new asset.
([Milestone 1, Blocker 3 item 3](milestones/01-baseline-original-experiment.md#blocker-3--environment-traps-that-have-nothing-to-do-with-themestation); [Milestone 4, things that will block a reproduction](milestones/04-coarse3d-backend.md#things-that-will-block-a-reproduction))

## 4. Weights and third-party mirrors

The original Hugging Face repos 404 even for a logged-in user. Substitutes (`sd2-community/stable-diffusion-2-1-base`, `nlightcho/stable-diffusion-2-1`, `flamehaze1115/wonder3d-v1.0`) are audited but not byte-identical, so this is a reproduction with substituted weights. Download the whole `flamehaze1115/wonder3d-v1.0` into `Wonder3D/ckpts/` (2.5 GB) and point the Wonder3D yaml at `./ckpts/`:

```bash
huggingface-cli login
huggingface-cli download flamehaze1115/wonder3d-v1.0 --local-dir Wonder3D/ckpts
```

InstantMesh additionally needs four network dependencies alive: `TencentARC/InstantMesh`, `sudo-ai/zero123plus-v1.2`, `facebook/dino-vitb16`, and rembg's `u2net.onnx` (about 8.8 GB on first use, into `~/.cache` and `~/.u2net`). Archive them before the report. The CLIP similarity metric needs about **600 MB** of weights in `~/.cache/huggingface` (revision pinned in `scripts/measure_concept_similarity.py`; no new package).
([Milestone 1, Blocker 2](milestones/01-baseline-original-experiment.md#blocker-2--the-pretrained-models-no-longer-exist-on-huggingface); [Milestone 3](milestones/03-instantmesh-standalone.md#reproducing-this); [Milestone 6](milestones/06-instantmesh-priors.md#environment-notes))

## 5. The separate `instantmesh` env

InstantMesh pins `diffusers==0.20.2`, `transformers==4.34.1`, `pytorch-lightning==2.1.2`; ThemeStation needs `diffusers==0.19.3`. Hence a second env (`/home/aubuntu/miniforge3/envs/instantmesh/bin/python`); `run.py` calls every stage as a subprocess, so no process needs both pin sets.

- Their README's `torch==2.1.0+cu121` has no `sm_120` kernels and silently returns zeros (section 1). Use torch 2.7.1+cu128.
- Do not install `xformers`; omitting it is safe (`zero123plus/pipeline.py:89` takes `AttnProcessor2_0` on torch >= 2.0).
- InstantMesh's own `requirements.txt` is broken today: accelerate is unpinned, so pip takes a version needing `huggingface_hub` >= 0.23, and `import diffusers` fails with `split_torch_state_dict_into_shards`. Pin `accelerate==0.24.1`; pin `setuptools<81`; add `onnxruntime`. The working recipe is [requirements-instantmesh-blackwell.txt](../requirements-instantmesh-blackwell.txt), every deviation annotated.
- `conda install -y -n instantmesh pip` (same no-pip trap as section 0).

```bash
conda create -y -n instantmesh python=3.10
conda install -y -n instantmesh pip
conda install -y -n instantmesh -c nvidia cuda-toolkit=12.8
IMPY=~/miniforge3/envs/instantmesh/bin/python
$IMPY -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
$IMPY -m pip install -r requirements-instantmesh-blackwell.txt
CUDA_HOME=~/miniforge3/envs/instantmesh TORCH_CUDA_ARCH_LIST="12.0" \
  $IMPY -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
```

([Milestone 3, install recipe](milestones/03-instantmesh-standalone.md#the-install-recipe-cannot-be-followed-as-written))

## 6. Before every `run.py` invocation

1. **`export CUDA_VISIBLE_DEVICES=0`.** [run.py:656](../run.py#L656) calls `os.environ.get("CUDA_VISIBLE_DEVICES").split(",")` unguarded; unset gives `AttributeError: 'NoneType' object has no attribute 'split'` in 0.02 s, and `scripts/run.sh` does not set it. `--gpu_ids` is an **index into** that variable (`run.py:657`), not a physical GPU id. `generate_concept.py` has the same line.
2. **The elevation offset is overridden by the directory name.** `run.py:659-660` replaces `--input_image_elevation_offset` whenever `--test_img_dir`'s last `_`-separated token is numeric: `elevation_0` with an explicit `20` silently gets 0. Use `elevation_20` for the owls.
3. **Pass a fresh `--log_root` per invocation.** [run.py:347](../run.py#L347) opens `{log_root}/{prior_key}.txt` with mode `"w"` (default `logs/<obj>.txt`), so a later invocation for the same object destroys the earlier log. It has **already destroyed one training log**: the baseline's Stage IV log, overwritten by a later `--export_mesh` run. Export-only reruns included.
4. **Do not use `--run_batch` if you need the DreamBooth checkpoints.** It injects `--remove_dreambooth_ckpt` into every child ([run.py:562](../run.py#L562)), deleting them after inference ([run.py:471-476](../run.py#L471)). Run single objects directly.
5. **`obj_name` must not carry a backend tag** (for example `owl_1_instantmesh`): the DreamBooth prompt is derived from it and silently becomes "a 3d model of sks owl instantmesh". Keep `obj_name` bare and separate backends with `--task_name`, and DreamBooth prior sets with `--prior_key` (milestone 6 used `instantmesh1024_owl_1` / `instantmesh256_owl_1` this way, prompt `a 3d model of owl, in the style of sks`).
6. Optional: `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

([Milestone 1, Blocker 3 items 7 to 11](milestones/01-baseline-original-experiment.md#blocker-3--environment-traps-that-have-nothing-to-do-with-themestation); [Milestone 5](milestones/05-stage2-from-instantmesh.md#four-things-that-will-block-or-corrupt-a-reproduction); [Milestone 6](milestones/06-instantmesh-priors.md))

## 7. After every `run.py` invocation: verify artifacts, not messages

`run_bash()` ([run.py:24](../run.py#L24), `run.py:24-44`) never inspects `process.returncode`. A failed stage still prints its "... generated!" line and `run.py` moves on. Success messages mean nothing: check the artifact on disk (checkpoint, mesh, image directory, `max_steps=5000` in the log), and read `logs/<obj>.txt`. Run one `--flag` per invocation to see which stage failed. This is how a dash-vs-bash defect (`set -o pipefail` rejected by `/bin/sh`) stayed invisible: the script died in milliseconds while `Coarse3D model of owl_1 generated!` printed. `run_bash` is deliberately left alone, because raising would change all eight stages at once.

A Stage III OOM likewise does not announce itself: the first DreamBooth dies at step 1 of 150 and the next three steps fail with misleading `HFValidationError` / `Instance data ... doesn't exist` / `FileNotFoundError` messages. Scroll up for the OOM.
([Milestone 4, `run_bash` ignores exit codes](milestones/04-coarse3d-backend.md#run_bash-ignores-exit-codes); [Milestone 1, a failure mode worth remembering](milestones/01-baseline-original-experiment.md#a-failure-mode-worth-remembering))

## 8. The InstantMesh coarse-3D path

```bash
# 1. mesh (instantmesh env), ONE image
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/instantmesh/bin/python run.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20/owl_1.png --export_texmap

# 2. render + fit (themestation env; section 3 exports first)
PATH=~/miniforge3/envs/themestation/bin:$PATH PYTHON=python \
  scripts/run_coarse3d_instantmesh.sh owl_1 0 30000 \
  InstantMesh/outputs/instant-mesh-large/meshes/owl_1.obj

# or the pipeline driver, which does both
python run.py --test_img_dir data/concept_images/elevation_20 --obj_name owl_1 \
  --gpu_ids 0 --get_coarse_3d --coarse_3d_backend instantmesh \
  --task_name demo --seed 42 --port 30000
```

- **A second coarse fit into an existing experiment directory is not picked up.** Lightning does not overwrite the checkpoint; the second fit lands as `epoch=0-step=5000-v1.ckpt`, which nothing reads, so consumers would keep the first fit's geometry. `run_coarse3d_instantmesh.sh` therefore refuses (exit 3) and names the exp dir to remove. The view directory, by contrast, is overwritten in place.
- The renderer (`scripts/instantmesh_ortho_views.py`) still requires a CUDA GPU (nvdiffrast `RasterizeCudaContext`).
- The InstantMesh mesh is not bit-reproducible even with `--seed` (two `owl_1` runs: 5,609,376 B vs 5,623,298 B). Compare distributions or fix one mesh and reuse it.
- `run.py` applies `resize_foreground(image, 0.85)` to every input not run with `--no_rembg`; any opaque RGB input (including Stage I DreamBooth output) goes through rembg. `onnxruntime` is required (`import rembg` is top-level at `run.py:5`).
- VRAM: a bare InstantMesh `run.py` prints no memory number; go through `scripts/instantmesh_vram_wrap.py`. Nothing can run co-resident with it (22,553 MiB of 24,463).

([Milestone 4](milestones/04-coarse3d-backend.md#reproducing-this); [Milestone 3](milestones/03-instantmesh-standalone.md#output-format-and-runpy-behaviour))

## 9. Stage II and later (memory and disk)

- Stage II fits in 24 GB only with the fp16 guidance, `LoRAAttnProcessor2_0`, the ContextualLoss 64x64 cap (`THEMESTATION_CX_MAX_FEATURE_SIZE=0` restores the original maths) and checkpointed isosurface evaluation (`THEMESTATION_ISOSURFACE_CHECKPOINT=0` disables). These are already in the code.
- Disk: about **15 GB per asset**, almost all Stage III. `--remove_dreambooth_ckpt` deletes them after Stage IV; leave it off while iterating, on for the final run. Stage I generation writes about 37 GB of checkpoints before cleanup.
- Output lands in five roots (`Wonder3D/outputs/`, `Wonder3D/instant-nsr-pl/exp/`, `dreambooth/ckpt/` and `data/`, `outputs/<task>/<obj>/`, `outputs_video/<task>/<obj>/`), all gitignored. Curated results go in `results/`. The pipeline also writes `owl_<id>` renderings into the tracked `data/` tree; `.gitignore` covers them.
- Milestone 5 reproduction command (single invocation, separate log root):

```bash
export CUDA_VISIBLE_DEVICES=0
python run.py --get_optim_3d --export_mesh --coarse_3d_backend instantmesh \
  --obj_name owl_1 --test_img_dir data/concept_images/elevation_20 \
  --input_image_elevation_offset 20 --task_name instantmesh \
  --log_root ./logs/milestone5-instantmesh --gpu_ids 0 --seed 42 --port 29517
```

([Milestone 1, fitting Stage II into 24 GB](milestones/01-baseline-original-experiment.md#fitting-stage-ii-into-24-gb); [Milestone 5](milestones/05-stage2-from-instantmesh.md#reproducing-this))

## 10. Reproducing the scores

```bash
python scripts/measure_concept_similarity.py --concept data/concept_images/elevation_20/owl_1.png \
  --renders outputs/instantmesh-priors-256/instantmesh256_owl_1/save/it5000-test
```

Repeat for `outputs/instantmesh-priors-1024/instantmesh1024_owl_1/...`, `outputs/demo/owl_1/...` and `outputs/instantmesh/owl_1/...`, then pair by camera index. Needs the ~600 MB CLIP weights from section 4; runs on CPU, deterministic.
([Milestone 6, reproducing the scores](milestones/06-instantmesh-priors.md#reproducing-the-scores))
