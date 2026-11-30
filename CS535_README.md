# ThemeStation — CS535 Project Fork

> **This repository is a fork of [ThemeStation](https://github.com/3DThemeStation/ThemeStation), made for CS535 Computer Graphics at SUNY Polytechnic Institute.**
> The original work, code and paper belong to the ThemeStation authors (Wang et al., SIGGRAPH 2024). See the original [README.md](README.md) for their setup and usage instructions and for how to cite them.

This file tracks what our team adds to the project. The original README is unchanged.

---
**Course:** CS535 Computer Graphics, SUNY Polytechnic Institute
**Professor:** Dr.Reale

---

## Project Goal

The original authors left one item unfinished in their to-do list:

- [ ] **Update our code to support more powerful image-to-3D models, such as InstantMesh/CRM, to obtain the initial 3D**

Our project is to finish that item: let ThemeStation use a newer image-to-3D model, either [InstantMesh](https://github.com/TencentARC/InstantMesh) or [CRM](https://github.com/thu-ml/CRM), in place of Wonder3D to build the initial (coarse) 3D model in Stage II, and then compare the results.

---

## How the Initial 3D Is Made Currently (Baseline)

In the original code, Wonder3D produces the initial 3D model. This happens in the first two steps of `run_pipe()` in [run.py](run.py):

1. **Multi-view images:** [run.py:54](run.py#L54) runs `Wonder3D/run_mv.sh` on the concept image. It writes multi-view RGB and normal images to `Wonder3D/outputs/cropsize-192-cfg3.0/`.
2. **Coarse 3D reconstruction:** [run.py:77](run.py#L77) runs `Wonder3D/instant-nsr-pl/run_coarse3d.sh`. This trains an instant-nsr-pl SDF and saves a checkpoint to:
   ```
   Wonder3D/instant-nsr-pl/exp/mesh-ortho-{obj_name}/ckpts/epoch=0-step=5000.ckpt
   ```

Later stages load that checkpoint, not a mesh file:

- `scripts/run_optimization.sh`, `scripts/run_coarse3d_video.sh` and `scripts/run_render_init_images.sh` pass it in as `system.geometry_convert_from`, together with `system.prev_cfg_dir=Wonder3D/instant-nsr-pl/configs/parsed.yaml`.
- [configs/theme-station-optimization.yaml](configs/theme-station-optimization.yaml) is tuned to match Wonder3D's network: `mlp_network_config.otype: VanillaMLPWon3D`, `global_step_offset: 5000` (the number of Wonder3D training steps) and `geometry_convert_inherit_texture: true`.
- The checkpoint path is hard-coded in several places in `run.py` (lines 79, 93, 118 and 211, with more in the resume logic around lines 271–325).

**Why this matters:** InstantMesh and CRM output a textured **mesh** (`.obj`/`.glb`), not an instant-nsr-pl checkpoint. So swapping models is more than changing one script. The way Stage II receives its initial geometry (and texture) has to change too.

---

## Planned Approach

_Draft. We will update this section as decisions are made._

1. **Pick the model:** ~~InstantMesh or CRM (or both)~~ — **decided: InstantMesh.** Measured on 2026-11-30: ~35 s per image, outputs a mesh with a baked 1024x1024 UV texture map, peaking at **22,553 MiB of 24,463 (`nvidia-smi`, post-reboot)** — slightly above Stage II's 21.5 GB, so there is under 2 GB of headroom and nothing can run co-resident with it. See [Milestone 3](#milestone-3--instantmesh-standalone).
2. **Add a coarse-3D step that uses the new model:** run it on the background-removed concept image in `data/concept_images/` and save the output mesh. Keep Wonder3D as the default and add a `run.py` flag to choose the backend.
3. **Load the mesh into Stage II.** Options we are looking at:
   - **Option A: mesh → SDF initialization.** `ImplicitSDF` can already initialize from a mesh with `shape_init: "mesh:<path>"` ([implicit_sdf.py:163](threestudio/models/geometry/implicit_sdf.py#L163)). However, `ThemeStation.on_fit_start()` currently raises `"not implemented error"` when `shape_init` is set ([themestation.py:98-102](threestudio/systems/themestation.py#L98-L102)), so that guard needs to be addressed. Texture would not be inherited, so color would need to be learned or baked separately.
   - **Option B: fit a Wonder3D-compatible checkpoint from the mesh.** Train a short instant-nsr-pl / threestudio stage on renders of the InstantMesh/CRM mesh so the rest of the pipeline stays unchanged.

   _Evidence from milestone 3 (2026-11-30):_ InstantMesh emits a real mesh **plus a baked UV texture map**, which Option A can consume directly via `shape_init`, whereas Option B would discard that texture and spend training time rebuilding it. That leans Option A. It is not settled, because Option A does not inherit texture the way `geometry_convert_inherit_texture: true` does from a checkpoint, and the `on_fit_start()` guard still has to be dealt with either way.
4. **Update the rendering scripts** that read the coarse 3D (`run_coarse3d_video.sh`, `run_render_init_images.sh`) so the DreamBooth concept-prior step still gets its random views.
5. **Evaluate:** run the same concept images and reference models through the Wonder3D baseline and the new backend, then compare initial-3D quality, final-3D quality and runtime.

---

## Progress Tracker

### Milestones

- [x] Environment set up and the original pipeline runs end to end (Wonder3D baseline) — 2026-11-29, see [Original Experiment: Notes and Results](#original-experiment-notes-and-results)
- [X] Baseline results generated for our test set — `owl_1` done; `owl_0` and any further concept images still to run if time allows
- [x] New model installed and run on our concept images on its own - Using Instant Mesh — 2026-11-30, both owls in 69 s, see [Milestone 3 — InstantMesh standalone](#milestone-3--instantmesh-standalone)
- [ ] New model added as a coarse-3D backend in `run.py`
- [ ] Stage II accepts the new initial 3D (Option A or B above)
- [ ] Rendering / DreamBooth steps work with the new initial 3D
- [ ] Full pipeline runs end to end with the new backend
- [ ] Comparison against the Wonder3D baseline (qualitative + runtime)
- [ ] Final report / presentation


## Notes & Known Issues

- **Possible path mismatch in the original code:** the "skip if coarse 3D exists" check at [run.py:79](run.py#L79) builds the path without `{suffix}`, but the paths at lines 93, 118 and 211 include it. For concept images named `*_clipdrop-background-removal.png`, the check may never find the existing checkpoint. We may fix this while reworking the step.
- Hardware / environment notes: see [Original Experiment: Notes and Results](#original-experiment-notes-and-results) below (RTX 5090 Laptop 24 GB / `sm_120`, Ubuntu 24.04, torch 2.7.1+cu128, CUDA 12.8 toolkit in-env).

---

## Original Experiment: Notes and Results

> Everything in this section is about reproducing the **unmodified ThemeStation pipeline**
> (the Wonder3D baseline, milestone 1). It is written so that someone starting from a fresh
> clone and a fresh machine can get the same result without rediscovering any of it.
>
> Run date: **2026-11-29**. Test case: `owl_1` (`data/concept_images/elevation_20/owl_1.png`),
> reference model `data/reference_models/models/owl.glb`, seed 42.

### Headline finding

**ThemeStation as published cannot be run today, on any machine, without changes.** The three
pretrained weight repositories it depends on have been removed from HuggingFace, and the pinned
`torch==1.13.1+cu117` has no kernels for any GPU newer than an RTX 3090/A100. Both problems have
to be solved before a single stage runs. Everything below is the record of doing that.

### Hardware and host software used

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24463 MiB, **compute capability 12.0 (`sm_120`, Blackwell)** |
| Driver | 595.71.05 (CUDA 13.2) |
| OS | Ubuntu 24.04.4 LTS, kernel 6.17.0-35 |
| conda | miniforge3 26.3.2 |
| Blender | **not installed** (not needed for `owl`; see "Data that ships with the repo") |

The 24 GB VRAM ceiling is the single most important fact about this machine: the published
configuration assumes a substantially larger card, and Stage II needed five separate memory fixes.

### Data that ships with the repo

- `data/concept_images/elevation_20/{owl_0,owl_1}.png` and `elevation_0/{fantastical_diorama_0,fantastical_diorama_1}.png`
- `data/reference_models/models/owl.glb`
- Pre-rendered reference views: `renderings/elevation_20/owl` (30 images) and `renderings/elevation_rand/owl` (60 files)

**Only `owl` is runnable out of the box.** `fantastical_diorama` has concept images but *no*
reference renderings, and generating them needs Blender 3.2.2 plus the source `.glb`, neither of
which is in the repo. So `scripts/run.sh` (which targets `owl_1`) is the only ready-to-run entry
point; `scripts/run_batch.sh` (which targets `elevation_0`) is not.

### Blocker 1 — the pinned PyTorch silently computes garbage on this GPU

`requirements.txt` pins `torch==1.13.1+cu117`. On `sm_120`:

```
torch 1.13.1+cu117 cuda 11.7
arch_list ['sm_37','sm_50','sm_60','sm_70','sm_75','sm_80','sm_86']   # no sm_120
device cap (12, 0)
MATMUL OK 0.0        # <-- a 1000x1000 random matmul sums to exactly 0.0
```

This is the dangerous failure mode: PyTorch prints a warning but **does not raise**.
`torch.randn(..., device='cuda')` returns all zeros and every kernel is a no-op, so the pipeline
would appear to run and emit meaningless output. (CUDA init also hung for ~6 minutes first.)
Anyone reproducing this on a 50-series card must check `torch.cuda.get_arch_list()` before trusting
any result.

Resolved with **torch 2.7.1+cu128** (2.7.0 is the first release whose wheels carry `sm_120`),
verified: `arch_list` contains `sm_120` and the same matmul returns `16493.4`.

### Blocker 2 — the pretrained models no longer exist on HuggingFace

All three upstream weight repos return 404 **for a logged-in user**:

| repo id in the code | unauthenticated | authenticated `model_info` |
|---|---|---|
| `stabilityai/stable-diffusion-2-1-base` | 401 | 404 `RepositoryNotFoundError` |
| `stabilityai/stable-diffusion-2-1` | 401 | 404 `RepositoryNotFoundError` |
| `lambdalabs/sd-image-variations-diffusers` | 401 | 404 `RepositoryNotFoundError` |

This is **not** a gating/permissions problem. The same token reads gated repos fine
(`black-forest-labs/FLUX.1-dev` → `gated=auto`, `meta-llama/Llama-3.2-1B` → `gated=manual`), and
`stabilityai/sd-vae-ft-mse` from the same org still resolves. The SD 2.x family has been withdrawn.
Every stage depends on these: three DreamBooth trainings, all four prompt processors, both VSD
guidances, and Wonder3D's VAE/CLIP/scheduler.

Substitutes used, each audited against the known properties of the original:

| original | substitute | why it is the right one |
|---|---|---|
| `stabilityai/stable-diffusion-2-1-base` | `sd2-community/stable-diffusion-2-1-base` | unet `sample_size=64`, `cross_attention_dim=1024`, `attention_head_dim=[5,10,20,20]`; text encoder CLIPTextModel 1024-dim/23 layers/vocab 49408; PNDMScheduler **`prediction_type=epsilon`** |
| `stabilityai/stable-diffusion-2-1` | `nlightcho/stable-diffusion-2-1` | unet `sample_size=96` (768 px) and DDIM **`prediction_type=v_prediction`** — correct for the non-base model |
| `lambdalabs/sd-image-variations-diffusers` | `flamehaze1115/wonder3d-v1.0` | this is the *same repo as the Wonder3D UNet* and is a complete `MVDiffusionImagePipeline` saved with `_diffusers_version 0.19.3` (ThemeStation's exact pin). It ships `vae/`, `image_encoder/` (CLIPVisionModelWithProjection, `projection_dim=768`), `feature_extractor/` and `scheduler/` — precisely the four components Wonder3D took from lambdalabs, so one download replaces the dependency |

**`sample_size` is the discriminator you must check:** many repos named "stable-diffusion-2-1" are
the 768 model and are *not* drop-ins for `-base`. Of 141 search hits only 17 had the correct
512/1024 unet shape.

> Because the originals are gone, these mirrors cannot be
> verified byte-identical to what the authors used. Our numbers are a *reproduction with
> substituted weights*, not a bit-exact rerun.

#### Getting the Wonder3D checkpoint

The README links a OneDrive share that cannot be scripted. The authors also mirror it publicly at
`flamehaze1115/wonder3d-v1.0`. Download the **whole** repo into `Wonder3D/ckpts/` (2.5 GB), then
point both config keys at it:

```yaml
# Wonder3D/configs/mvdiffusion-joint-ortho-6views.yaml
pretrained_model_name_or_path: './ckpts/'   # was lambdalabs/sd-image-variations-diffusers
pretrained_unet_path: './ckpts/'
```

The README's "make sure you have `unet`, `scheduler.bin` ..." listing is misleading — only `unet/`
is read from `ckpts` by the original code (`test_mvdiffusion_seq.py:254`); the rest came from lambdalabs.

### Blocker 3 — environment traps that have nothing to do with ThemeStation

These cost real time and none of them produce an obvious error message.

1. **`pip` installs into the wrong Python.** `conda create -n themestation python==3.10` produces an
   env with no `pip` of its own, so after `conda activate` the `pip` on `PATH` was pyenv's 3.9
   (`cp39` wheels, a 2.3 GB torch install into the wrong interpreter). Run `conda install -y pip`
   first and always use `python -m pip`.
2. **`python==3.10` means exactly 3.10.0** (Oct 2021), whose `Python.h:44` includes `<crypt.h>`,
   which Ubuntu 24.04 no longer ships. Every source build dies with
   `fatal error: crypt.h: No such file or directory` (this is what kills `pysdf`).
   Fix without sudo: `conda install -y -c conda-forge libxcrypt`. Or pin `python=3.10` (single `=`).
3. **`which nvcc` is the wrong nvcc.** This host has CUDA 13.2/13.3 under `/usr/local`, but
   `/usr/bin/nvcc` (Ubuntu's `nvidia-cuda-toolkit`, **CUDA 12.0**) shadows them, and CUDA 12.0
   cannot target `sm_120` at all. We installed `cuda-toolkit=12.8` *inside the conda env*.
4. **Conda's CUDA headers are not where PyTorch looks.** `cpp_extension` adds `$CUDA_HOME/include`,
   but conda puts them in `$CONDA_PREFIX/targets/x86_64-linux/include`. Without `CPATH` the nerfacc
   JIT build fails at `cuda_runtime_api.h: No such file or directory` — *after* its `.cu` files
   compiled fine, which makes it look like an nvcc problem when it is a host-compiler problem.
5. **`setuptools>=81` removed `pkg_resources`**, which both `pytorch-lightning==2.0.0` and
   tiny-cuda-nn's `setup.py` import. Pin `setuptools<81`.
6. **`pip install -r requirements.txt` cannot work as one command.** `git+.../nvdiffrast` fails at
   the metadata stage (`run 'pip install' with --no-build-isolation`), and because pip resolves the
   whole file before installing anything, that one failure aborts **every** package. The `git+`
   entries must be installed separately, after torch, with `--no-build-isolation`.
7. **Six shell scripts end with a bare `\` and no trailing newline** (`tail -c 1` = `5c`):
   `scripts/run_{coarse3d_video,optimization,optimization_resume,render_init_images}.sh` and
   `dreambooth/scripts/run_train_{init,reference}.sh`. Bash then passes a literal `\` as an extra
   argument and threestudio dies with
   `TypeError: ExperimentConfig.__init__() got an unexpected keyword argument '\'`.
   This affects `run_optimization.sh`, i.e. the main Stage II script. Fix is one byte per file:
   append a newline.
8. **`run.py` requires `CUDA_VISIBLE_DEVICES` to be set** — `run.py:413` calls
   `os.environ.get("CUDA_VISIBLE_DEVICES").split(",")`, which raises `AttributeError` if unset, and
   `scripts/run.sh` does not set it. `export CUDA_VISIBLE_DEVICES=0` before running.
9. **`run.py` reports success even when a stage fails.** `run_bash()` (run.py:24-40) never checks
   the subprocess return code, so you get `Multi-view images of owl_1 generated!` immediately after
   a traceback. **Always read `logs/<obj>.txt`; never trust the "generated!" lines.**

### Dependency pins that had to change

| `requirements.txt` | used instead | reason |
|---|---|---|
| `torch==1.13.1+cu117` | `torch==2.7.1+cu128` | no `sm_120` kernels in 1.13.1 |
| `torchvision==0.14.1` | `torchvision==0.22.1+cu128` | must match torch |
| `triton==2.1.0` | `triton==3.3.1` | required by torch 2.7.1; the old pin drags torch back down |
| `xformers==0.0.16` | **removed entirely** | see below |
| `numpy` (unpinned → 2.x) | `numpy<2` → 1.26.4 | `np.Inf` was removed in NumPy 2.0 and `pytorch_lightning==2.0.0` uses it (`model_checkpoint.py:445`) |
| `opencv-python` (unpinned → 5.1) | `opencv-python<4.10`, `opencv-python-headless<4.10` | OpenCV 5 requires `numpy>=2` |
| `libigl` (unpinned → 2.6.3) | `libigl==2.5.1` | 2.6 dropped `fast_winding_number_for_meshes`, `point_mesh_squared_distance`, `read_obj`, which `threestudio/utils/ops.py:7` imports |
| `huggingface_hub` (unpinned) | `huggingface_hub==0.25.2` | `diffusers==0.19.3` imports `cached_download`, removed in hub 0.26 |
| (not pinned) | `setuptools<81` | restores `pkg_resources` |

Everything else kept its original pin, including `pytorch-lightning==2.0.0`, `diffusers==0.19.3`,
`transformers==4.28.1`, `accelerate==0.24.1`, `nerfacc==0.5.2` and `torchmetrics==1.2.0`.

#### xformers is unusable on Blackwell

`xformers==0.0.16` is welded to torch 1.13.1. The torch-2.7.1-matched build (`0.0.31`) installs but
**hard-aborts the process** on the first attention call, for every shape and dtype tried:

```
CUDA error (.../flash-attention/hopper/flash_fwd_launch_template.h:188): invalid argument
```

It dispatches the Hopper (`sm_90`) FlashAttention kernel on Blackwell. This is a CUDA abort, not a
Python exception, so it cannot be caught. Two steps are needed, both of them:

1. `python -m pip uninstall -y xformers`, so `is_xformers_available()` is False everywhere, and
2. set `enable_xformers_memory_efficient_attention: false` in
   `Wonder3D/configs/mvdiffusion-joint-ortho-6views.yaml`, because
   `Wonder3D/test_mvdiffusion_seq.py:270` **raises** if the flag is true and xformers is missing.

No quality or memory cost: torch 2.7 uses native SDPA (`AttnProcessor2_0`) by default.

### Code changes that were genuinely required

Minimal, and each one is a real bug or a hard hardware limit — not a preference.

| file | change | why |
|---|---|---|
| `Wonder3D/mvdiffusion/models/transformer_mv2d.py` | rewrote `MVAttnProcessor` to accept `cross_domain_attention` and use SDPA | **upstream bug.** `BasicMVTransformerBlock.forward` always passes `cross_domain_attention=...`, but only `XFormersMVAttnProcessor` accepted it. Wonder3D's non-xformers path has therefore *never worked*; it was only ever run with xformers. Mirrors the xformers version exactly. |
| `threestudio/utils/misc.py`, `launch.py`, `threestudio/systems/themestation.py`, `threestudio/models/prompt_processors/base.py` | `torch.load(..., weights_only=False)` | torch ≥2.6 flipped the default to `True`, which rejects the omegaconf `ListConfig` inside checkpoints this pipeline writes itself |
| `threestudio/models/guidance/stable_diffusion_vsd_guidance.py` | load the DreamBooth unet with `torch_dtype=self.weights_dtype` | **latent bug.** `from_pretrained(..., unet=unet, torch_dtype=...)` does not cast a module passed in by the caller, so the unet stayed fp32 → `mat1 and mat2 must have the same dtype, but got Half and Float`. Hidden only by the original `half_precision_weights: false`. |
| `threestudio/models/guidance/stable_diffusion_vsd_guidance.py` | use `LoRAAttnProcessor2_0` when SDPA exists | the legacy `LoRAAttnProcessor` materialises the full `[b*heads, q, k]` matrix. Verified identical constructor signature **and** identical LoRA `state_dict` keys — a numerically equivalent swap. |
| `threestudio/models/geometry/base.py` | gradient-checkpoint the isosurface field evaluation | see "the real memory hog" below. **Output is mathematically identical.** |
| `loss/contextual.py` | cap VGG feature maps to 64×64 before the CX computation | see below. **This one is an approximation, not an equivalence.** |
| 6 shell scripts | append a trailing newline | the stray-`\` bug above |
| `dreambooth/scripts/run_train_{init,concept,reference}.sh` | add `--gradient_checkpointing` | OOM; recomputes activations, so gradients and results are unchanged |
| `configs/*.yaml`, `dreambooth/**`, Wonder3D config | repo-id substitutions | the models no longer exist |
| `dreambooth/scripts/run_generate_concept_{single,group}.sh` | delete a trailing `done;` | **upstream bug.** Both scripts end with a loop terminator that has no `for`/`while`. bash rejects it at *parse* time, so **Stage I concept generation could never run as shipped**. See "Experiments beyond the baseline" below. |
| `dreambooth/scripts/run_generate_concept_{single,group}.sh` | add `--gradient_checkpointing` | same 24 GB OOM as the Stage III scripts — same batch size, resolution and `--train_text_encoder` |
| `dreambooth/text2img.py` | `torch_dtype=torch.float16` on the pipeline *and* on the unet/text encoder; chunk the sampling | **upstream bug.** `dtype=` is not a `from_pretrained` parameter, so it was ignored and generation ran in fp32; and caller-supplied modules are never cast. OOM at 24 GB. |
| `dreambooth/generate_concept.py` | `;` → `&&` before the cleanup step | **upstream bug.** Checkpoints were deleted even when generation failed, destroying the training run it would need to retry from |
| `launch.py` | scope a `torch.load` shim around the `--export` path | `--export` is the one path where **PyTorch Lightning** loads the checkpoint itself, so our own `weights_only=False` call sites never apply. The `add_safe_globals` alternative needs 19 entries, one of which is `getattr` — allowing that gives up the exact property `weights_only` provides, so it would be security theatre. |

### Fitting Stage II into 24 GB

Stage II OOM'd five times. The measured breakdown is worth recording: after constructing the system
and moving it to the GPU, **only 7.7 GB is weights** (the four SD 2.1 UNets dominate; the LoRA
layers are 10 MB each, geometry 221 MB, contextual VGG 80 MB). The other ~15.7 GB was activations.

1. **fp32 guidance → fp16.** `half_precision_weights: false` → `true`. This is threestudio's *own
   default* (`stable_diffusion_vsd_guidance.py:53`); ThemeStation explicitly overrode it. Frees ~7 GB.
2. **DreamBooth unet dtype fix** (above) — required once fp16 is on.
3. **`LoRAAttnProcessor2_0`** — frees ~850 MB, numerically equivalent.
4. **ContextualLoss cap.** `loss/contextual.py` builds an `(N, H*W, H*W)` distance matrix. With VGG19
   `relu3_4` at the configured 512×512 render size the feature map is 128×128, so `H*W = 16384` and
   **each** intermediate is `16384² × 4 B = 1.07 GB` — and `contextual_loss()` allocates several,
   all retained for backward (~8–10 GB). Capping the feature map to 64×64 brings one full
   forward+backward to **0.99 GB**. Standard Contextual-Loss implementations downsample for exactly
   this reason, but **this does change the loss slightly** — it is the one fix that is an
   approximation. Set `THEMESTATION_CX_MAX_FEATURE_SIZE=0` to restore the original behaviour.
5. **The real memory hog: the isosurface field evaluation.**
   `BaseImplicitGeometry._isosurface` evaluates the implicit field over the entire
   `isosurface_resolution: 192` grid — **7,077,888 points** — in a single call, keeping every MLP
   activation alive for backward. (`isosurface_chunk` defaults to `0`, and `chunk_batch` with
   `chunk_size <= 0` simply calls the function directly, so the "chunking" never happens.)
   Gradient-checkpointing that evaluation recomputes the activations in backward instead.
   **Mathematically identical**, and it preserves `isosurface_resolution: 192` and the 512×512
   render size — no geometry or render quality was traded away. Disable with
   `THEMESTATION_ISOSURFACE_CHECKPOINT=0`.

Result: Stage II runs at **21.5 GB of 24 GB**.

Of these, only #4 (ContextualLoss) perturbs the published maths. The batch size, resolution,
learning rates, step counts, loss weights and seed are all unchanged from the published config.

### Exact commands that reproduce this

```bash
# --- environment -------------------------------------------------------------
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

# --- weights -----------------------------------------------------------------
huggingface-cli login     # still needed for general hub access
huggingface-cli download flamehaze1115/wonder3d-v1.0 --local-dir Wonder3D/ckpts

# --- run (owl_1) -------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python run.py --test_img_dir data/concept_images/elevation_20 --obj_name owl_1 \
  --gpu_ids 0 --get_multi_view --get_coarse_3d --train_dreambooth --get_optim_3d \
  --task_name demo --seed 42 --port 30000 --remove_dreambooth_ckpt
```

Running the four stages one at a time (one `--flag` per invocation) is strongly recommended: because
`run.py` ignores subprocess exit codes, a single end-to-end invocation hides which stage failed.

### Results

All timings are wall clock on the hardware above, `owl_1`, seed 42.

| stage | what it produces | time | outcome |
|---|---|---|---|
| I — Wonder3D multi-view | 6 RGB + 6 normal views, 256×256 | **67 s** | OK |
| II — coarse 3D (instant-nsr-pl, 5000 steps) | SDF checkpoint + marching-cubes mesh | **~6 min** | OK |
| III — DreamBooth ×3 + img2img | concept prior, reference prior, 20 pseudo-views | **15 min 41 s** | OK |
| IV — DSD optimization (5000 steps) | final theme-aware 3D asset | **1 h 53 min 42 s** (1.36 s/it) | OK |
| mesh export (`scripts/export_mesh.sh`) | textured OBJ + MTL + baked texture | **1 min 28 s** | OK |

**Stage I.** `Wonder3D/outputs/cropsize-192-cfg3.0/owl_1/` — 6 views, view-consistent (front and
back agree on the cape, belt and colouring). This is the main evidence that the substituted weights
behave correctly.

**Stage II.** `Wonder3D/instant-nsr-pl/exp/mesh-ortho-owl_1/ckpts/epoch=0-step=5000.ckpt` (98 MB).
Mesh `it5000-mc192.obj`: **109,664 vertices / 219,324 faces, watertight**, bounds
`[[-0.489,-0.420,-0.734],[0.495,0.495,0.740]]`. The validation renders (RGB / depth / normals) match
the ground-truth views closely.

**Stage III.** `dreambooth/ckpt/base_model/owl_1_text/checkpoint-{150,300}` (concept prior),
`dreambooth/ckpt/reference_model_elevation_rand/owl_1/checkpoint-150` (reference prior), and
`dreambooth/data/img2img_20views/owl_1_text/checkpoint-150_strength50/` (20 pseudo multi-views).
Peak VRAM ~23.7 GB of 24 GB even *with* gradient checkpointing — this stage has almost no headroom.

**Stage IV.** Completed all **5000/5000** steps at a steady **1.36 s/it**, using **21.5 GB of
24 GB**, GPU pegged at 100% throughout. Training took **1:52:59**; the whole invocation, including
model loading and the final 180-view test render, was **113 min 42 s**. Memory and iteration speed
were flat from step 1 to step 5000 — no drift, no late OOM.

Artifacts:

| path | contents |
|---|---|
| `outputs/demo/owl_1/ckpts/epoch=0-step=5000.ckpt` | final checkpoint, 248 MB (`last.ckpt` is identical) |
| `outputs/demo/owl_1/save/it5000-{0..7}.png` | final 8 validation views, RGB + normal side by side |
| `outputs/demo/owl_1/save/it5000-test/{0..179}.png` | 180-view turntable render |
| `outputs/demo/owl_1/save/it<N>-<v>.png` | validation renders every 100 steps, step 0 → 5000 |
| `outputs/demo/owl_1/configs/parsed.yaml` | fully resolved config for this run |

The result is the themed owl the paper describes: it keeps the reference model's silhouette and
pose while picking up the concept image's own detail — individually resolved feather markings, a
blue tunic with a yellow belt and clasp, distinct iris/pupil in the eyes. The normal map is smooth
and artefact-free, with the belt and cape edges resolved as real geometry rather than painted
texture. Qualitatively this matches the published Figure-1-style results.

The step-100 validation render is the cheapest health check available: it costs under three minutes
and a run that is going to diverge already looks wrong there. Worth doing before committing two
hours.

Note the total cost of one `owl_1` asset end to end on this hardware: **~2 h 17 min**
(67 s + 6 min + 15 min 41 s + 113 min 42 s). Budget accordingly when comparing against an
InstantMesh/CRM backend — Stage IV dominates everything else by an order of magnitude, and it is
the stage that is *unchanged* by swapping the initial-3D model. The backend swap only affects the
first ~7 minutes of the pipeline, so a faster coarse-3D stage cannot move the end-to-end number
much; what it can change is the *quality* of the mesh Stage IV starts from.

#### Exporting a mesh

Stage IV's output is a *checkpoint*, not a mesh. `sh scripts/export_mesh.sh` turns it into geometry
you can open in Blender or MeshLab, in 1 min 28 s:

```
outputs/demo/owl_1/save/it5000-export/
  model.obj        14 MB   70,684 vertices / 141,364 faces, 107,411 UVs
  model.mtl        67 B    references texture_kd.jpg
  texture_kd.jpg   520 KB  1024x1024 baked diffuse atlas
```

The exporter remeshes: Stage II's marching-cubes mesh is 109,664 v / 219,324 f, the export is
70,684 v / 141,364 f. The texture atlas looks like noise at a glance, but that is just UV-island
padding around correct charts — feather patterning, the blue tunic, the yellow belt, the eyes.

Two things had to be fixed before this worked, and both are generic rather than export-specific:

1. **`run.py` requires `CUDA_VISIBLE_DEVICES` to be set in the environment.** It reads the variable
   directly at [run.py:413](run.py#L413) and **ignores `--gpu_ids`** for this purpose. If it is
   unset the run dies in 0.02 s with `AttributeError: 'NoneType' object has no attribute 'split'`,
   which says nothing about the real cause. `generate_concept.py` has the identical line. Export
   `CUDA_VISIBLE_DEVICES=0` before anything else.
2. **A fifth `torch.load` site.** See the code-changes table — `--export` is the only path where
   Lightning loads the checkpoint itself, so the four call-site fixes did not cover it.

#### Where the output actually goes

One asset's results are spread across **five roots**, and the images and the video of the *same
render* go to **different roots**. There is no single result directory, which makes "did it work?"
annoyingly hard to answer:

| root | holds |
|---|---|
| `Wonder3D/outputs/` | Stage I multi-view images |
| `Wonder3D/instant-nsr-pl/exp/` | Stage II SDF checkpoint, mesh, coarse turntable |
| `dreambooth/ckpt/`, `dreambooth/data/` | Stage III priors and pseudo-views |
| `outputs/<task>/<obj>/` | Stage IV checkpoint, configs, **still images** |
| `outputs_video/<task>/<obj>/` | Stage IV **videos** |

The split is deliberate but undocumented upstream: `ThemeStation.__init__` hard-codes
`self.video_dir = "outputs_video"` ([threestudio/systems/themestation.py:41](threestudio/systems/themestation.py#L41)),
while everything else follows `exp_root_dir: "outputs"` from the config. So the final turntable
video is at `outputs_video/demo/owl_1/save/it5000-test.mp4` even though every other Stage IV
artifact is under `outputs/demo/owl_1/`. All of these roots are covered by the `outputs*` pattern
at `.gitignore:200`.

To avoid rediscovering this, `scripts/show_result.sh` prints an inventory of all of it and opens
the result:

```bash
./scripts/show_result.sh            # inventory, then open the turntable video
./scripts/show_result.sh -l         # inventory only (headless/ssh)
./scripts/show_result.sh -b         # also build a convergence video + contact sheet
./scripts/show_result.sh -n owl_0   # a different object
```

`-b` writes two derived views to `outputs_video/<task>/<obj>/review/` in under a second:
`convergence.mp4` (validation view 0 every 100 steps, step-labelled, 0 → 5000) and
`final_views.png` (the 8 final views tiled 4×2, RGB and normal per cell). The contact sheet is the
quickest way to confirm the result is consistent all the way around rather than only from the front.

**Disk cost.** One asset is about **15 GB**, almost all of it Stage III: each DreamBooth prior is a
full SD-2.1 copy (3.2 GB unet + 1.3 GB text encoder per checkpoint), so `dreambooth/ckpt/` alone
reaches 14 GB for a single object. `run.py --remove_dreambooth_ckpt` deletes them after Stage IV.
Leave it **off** while iterating — Stage IV is the stage that fails, and keeping the priors means a
retry costs 1 h 53 min instead of 2 h 09 min. Turn it on only for the final run or when running a
batch, or the disk fills quickly.

#### A failure mode worth remembering

The Stage III OOM does not announce itself. The first DreamBooth dies at step 1 of 150, no
`checkpoint-150` is written, and the next three steps then fail with errors that point somewhere
else entirely:

```
HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name':
    './ckpt/base_model/owl_1_text/checkpoint-150/unet'
ValueError: Instance data/img2img_20views/owl_1_text/checkpoint-150_strength50 images root doesn't exists.
FileNotFoundError: './data/img2img_20views/owl_1_text/checkpoint-150_strength50'
```

If you see those three, scroll *up*: the real error is an OOM in the first DreamBooth.

### ⚠️ The pipeline writes generated data into the tracked `data/` tree

`dreambooth/train_dreambooth.py` (~line 764) builds a derived instance-data folder by copying the
reference renderings next to the originals. Running `owl_1` therefore creates:

```
data/reference_models/renderings/elevation_rand/owl_1/   # 75 files, 16 MB, GENERATED
```

Note the naming trap: **`owl` is real input data; `owl_<id>` is generated.** They sit side by side
in the same folder and differ only by the trailing index.

**Fixed.** `.gitignore` now carries `data/reference_models/renderings/*/*_[0-9]*/`, which matches
the generated `owl_1` and `owl_0` while leaving the shipped `owl` tracked. The generated copy is
fully reproducible anyway — it is the 60 shipped renderings plus the 6 Wonder3D views and 8
img2img pseudo-views.

Everything else the pipeline emits was already covered, though not obviously: the `outputs*` rule
has **no leading slash**, so git applies it at any depth and it silently catches `outputs/`,
`outputs_video/` and `dreambooth/outputs/` too.

Because those rules hide *all* results, curated results now go in `results/` (tracked, a few MB per
run) — see [results/README.md](results/README.md). Checkpoints and intermediate renderings stay out.

`.gitignore` also carries `*.sh`, so local helper and driver scripts stay out of commits. One
gotcha worth knowing before you trust that line: **a `.gitignore` rule has no effect on a path git
already tracks.** The 25 upstream `.sh` files are tracked, so `*.sh` does not hide them — the 9
that carry pipeline fixes still show up as modified, which is what we want. The rule only bites on
*new* `.sh` files. If you ever do need to commit one: `git add -f path/to/script.sh`.

### Experiments beyond the baseline

Milestone 1 covered **Stage II only** — the 3D modelling pipeline, started from the concept image
that ships with the repo. The original README lays out more than that. Full inventory, so nobody
assumes the baseline is the whole of it:

| experiment | README section | status |
|---|---|---|
| Stage II: 3D asset modelling, one concept image | Inference / Stage II | **done** — `owl_1`, see Results above |
| Mesh export | Inference / Stage II | **done** — 1 min 28 s, see above |
| **Stage I: concept image generation** | Inference / Stage I | **done** — 320 images in 29 min 42 s, see below |
| Stage I: *controllable* generation via text | Inference / Stage I | not yet run (`generate_concept_control.sh`, adds an editing prompt) |
| Batch over many concept images | Inference / Stage II | not yet run (`scripts/run_batch.sh`) |
| Render a *new* reference model | Preparation | not yet run — needs **Blender 3.2.2** installed separately; only `owl.glb` ships |
| Second shipped concept image `owl_0` | — | not yet run (~2 h 17 min) |

Note the numbering clash: what the paper calls **Stage I** (making concept images) is *upstream* of
everything milestone 1 did, and what `run.py` calls stages I–IV are all sub-steps of the paper's
Stage II. The repo ships `owl_0.png` and `owl_1.png` already made, so the pipeline can be run
without ever touching concept generation — which is exactly why it is easy to miss.

#### Stage I could not run as shipped

Both `dreambooth/scripts/run_generate_concept_{single,group}.sh` end with a bare `done;` that has
no matching `for` or `while`. bash rejects that at **parse** time, so neither script ever executed a
single line — this is not a version-drift problem, it has never worked. The terminator is
vestigial, left behind when a loop was removed; deleting it is the whole fix.

It also needed `--gradient_checkpointing`, for the same reason the Stage III scripts did: batch 8 at
512x512 with `--train_text_encoder` does not fit in 24 GB.

Then the *inference* half failed too, separately, with a CUDA OOM in `text2img.py`. Two more bugs:

- **`dtype=torch.float16` is not a parameter of `DiffusionPipeline.from_pretrained`** — the name is
  `torch_dtype`. Being an unrecognised keyword it was swallowed silently, so every concept image was
  generated in **fp32**. Correcting the name is still not sufficient on its own: `from_pretrained`
  does not cast modules the caller passes in, so the unet and text encoder have to be loaded as fp16
  themselves. This is the same bug, in the same shape, as the one in the VSD guidance — upstream
  makes it twice.
- Even in fp16, `num_images_per_prompt=20` plus classifier-free guidance is a batch of **40 latents
  at 512×512** through the UNet in one call. Now drawn in chunks of 5
  (`THEMESTATION_T2I_CHUNK`). The image count is unchanged, and this branch passes no generator, so
  the samples are random either way.

**The expensive part of that failure was not the OOM.** `generate_concept.py` chained the training
and the cleanup with `;`, so `run_remove_optimizer.py` deleted all 8 checkpoints *after* generation
had already failed — 12 minutes of training destroyed, nothing left to retry from, and a rerun has
to redo the training. Changed to `&&`.

Worth knowing before running it: `--checkpointing_steps=25` with `--strat_checkpointing_step=75`
(sic — the typo is upstream's argument name) saves **8 checkpoints of ~4.6 GB each, about 37 GB**,
before the cleanup removes them. Check free disk first.

Running order matters here: DreamBooth training is ~12 min, then generation loads each of the 8
checkpoints in turn and samples 40 images at 100 steps from each.

#### Stage I results

After the four fixes, one run of

```bash
cd dreambooth
CUDA_VISIBLE_DEVICES=0 python generate_concept.py --obj_name owl --obj_type single \
    --base_dir ../data/reference_models/renderings/elevation_20 --gpu_ids 0 --port 20000
```

produces **320 concept images in 29 min 42 s** — 6 min 22 s of DreamBooth training (250 steps,
1.27 s/it) and ~23 min of sampling. Output lands in
`dreambooth/output/concept_image_single_elevation_20/owl/checkpoint-<N>/`, 40 images per
checkpoint for 8 checkpoints, 79 MB. The `ckpt/reference_model_elevation_20/` weights are deleted
automatically once generation succeeds.

The images are theme-consistent variations of the exemplar — the same horned owl, re-imagined with
different outfits, poses and colourways. That is exactly the paper's intent, and it is the input
Wonder3D consumes.

**Which checkpoint to take matters more than the README suggests**, and it is the reason upstream
saves 8 of them and says only "select the concept images you like":

| checkpoint | character |
|---|---|
| **75** | most diverse — varied outfits, poses and palettes, consistently **full-body** |
| 150 | strong style, but drifts to **close-up crops** |
| 250 | tightest fidelity, least variety — converges on one blue-coat/green-scarf outfit |

This is ordinary DreamBooth overfitting, but it has a pipeline consequence: **Wonder3D needs a whole
object, not a crop**, so the mid-range checkpoints produce images that cannot be used downstream at
all regardless of how good they look. Prefer the early checkpoints. A sample is in
[results/stage1-concept-generation/owl/](../results/stage1-concept-generation/owl/).

Note that concept images still need their background removed before Stage II — the README points at
Clipdrop or Photoshop for this, and that step is manual. The shipped `owl_0.png`/`owl_1.png` have
already had it done.

### What this means for the InstantMesh/CRM swap

- The Wonder3D baseline now runs end to end on this machine, so there is a baseline to compare against.
- Stage II sits at 21.5 GB of 24 GB and Stage III at ~23.7 GB. **Any new backend has to fit in what
  is left**, which is very little. Worth checking InstantMesh/CRM VRAM needs before committing.
- The `MVAttnProcessor` fix is Wonder3D-only and becomes dead code once Wonder3D is replaced.
- `loss/contextual.py`, `threestudio/models/geometry/base.py` and the VSD guidance fixes are in the
  *shared* Stage II path and will still be needed with InstantMesh or CRM.
- Reproduction now depends on third-party model mirrors. If those disappear too, the pipeline breaks
  again — consider archiving the weights somewhere the team controls.

---

## Milestone 3 — InstantMesh standalone

> Run date: **2026-11-30**. InstantMesh `instant-mesh-large`, inputs
> `data/concept_images/elevation_20/{owl_0,owl_1}.png` — the same images the Wonder3D baseline
> used, so the two are comparable. This milestone is InstantMesh **on its own**; nothing in
> `run.py` or Stage II has been touched yet.

### Headline

InstantMesh works on this machine and produces a clean textured mesh. Its published install
recipe fails here for the same two reasons ThemeStation's did, and its `requirements.txt` no
longer resolves to a working environment at all — **six things had to change before it ran once**.

On speed, with the comparison stated honestly: InstantMesh replaces Wonder3D's multi-view step
(67 s) *and* the instant-nsr-pl coarse-3D fit (~6 min) with a single ~35 s pass — roughly
**7 min to 35 s** for that portion. But this document already established in milestone 1 that
Stage IV dominates everything else by an order of magnitude, so **a faster coarse-3D stage cannot
move the end-to-end number much**. Speed is not the reason to prefer InstantMesh. The reason to
evaluate it is the *quality* of the mesh Stage IV starts from, which is what milestone 8 measures.

### The install recipe cannot be followed as written

InstantMesh's README says:

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url .../cu121
pip install xformers==0.0.22.post7
```

Both lines are wrong for this hardware, and in the same ways milestone 1 already documented:

1. **`torch 2.1.0+cu121` has no `sm_120` kernels.** Same silent-zeros failure as Blocker 1 — it
   does not raise, it returns garbage. Use `torch 2.7.1+cu128` and verify `get_arch_list()`
   before trusting anything. Our env reports
   `['sm_75','sm_80','sm_86','sm_90','sm_100','sm_120','compute_120']` and a non-zero matmul.
2. **xformers aborts on Blackwell**, as milestone 1 measured directly: xformers 0.0.31 dispatches
   the Hopper FlashAttention kernel on `sm_120` and hard-aborts the process
   (see [xformers is unusable on Blackwell](#xformers-is-unusable-on-blackwell)). That measured
   abort is the whole reason to leave it out; we did not install it here to re-confirm it.

   Omitting it is **safe**, and the code says why. `zero123plus/pipeline.py:89` checks
   `torch.__version__ >= '2.0'` *first* and takes `AttnProcessor2_0`, reaching
   `is_xformers_available()` at `:91` only on older torch. On torch 2.7.1 that branch is never
   taken, and every xformers reference in the repo is guarded, so nothing raises when it is
   absent.

   > **Correction.** An earlier draft of this section claimed `pipeline.py:185-186` would prefer
   > `XFormersAttnProcessor` "whenever xformers merely imports", and called omitting it
   > *required*. That is wrong twice over. Those lines sit in `DepthControlUNet.__init__`, which
   > is constructed only by `Zero123PlusPipeline.add_controlnet` (`:317-320`) — and
   > `add_controlnet` **has no call site anywhere in the repo** (`run.py`, `app.py`, `train.py`,
   > all of `src/`). The depth-controlnet path is unreachable during inference, so installing
   > xformers would not route InstantMesh's attention onto it. The decision stands on milestone
   > 1's measured abort; the mechanism in the earlier draft was invented from a fast read.

### Three more fixes, none of them in InstantMesh's docs

| # | problem | cause | fix |
|---|---|---|---|
| 3 | `ModuleNotFoundError: No module named 'pip'` | `conda create -n <env> python=3.10` does not install pip | `conda install -y -n <env> pip` |
| 4 | `ImportError: cannot import name 'split_torch_state_dict_into_shards'` on `import diffusers` | `transformers==4.34.1` → `tokenizers==0.14.1` caps `huggingface_hub<0.18`, but **accelerate is unpinned**, so pip takes 0.32.1, which needs hub ≥ 0.23 | pin `accelerate==0.24.1` |
| 5 | `ModuleNotFoundError: No module named 'pkg_resources'` then `'onnxruntime'` | `setuptools>=81` dropped `pkg_resources` (lightning imports it); `rembg` declares no runtime | pin `setuptools<81`, add `onnxruntime` |

Fix 4 is worth dwelling on: **InstantMesh's `requirements.txt` was correct when published and is
broken now**, purely because one dependency is unpinned and the ecosystem moved. Anyone cloning
it today hits this on the first `import diffusers`. Fixes 3 and 5 are the same traps
`requirements-blackwell.txt` already records for the baseline env.

The working recipe is [requirements-instantmesh-blackwell.txt](requirements-instantmesh-blackwell.txt),
with every deviation annotated in place.

### Why a separate conda env

InstantMesh pins `diffusers==0.20.2`, `transformers==4.34.1`, `pytorch-lightning==2.1.2`.
ThemeStation needs `diffusers==0.19.3` (its VSD guidance uses the 0.19.3-era `LoRAAttnProcessor` /
`AttnProcsLayers`, and the `huggingface_hub==0.25.2` pin exists *because* 0.19.3 imports
`cached_download`). Upgrading in place would risk the baseline that took 11 fixes to stabilise.

A second env costs nothing architecturally: `run.py` already invokes every stage as a subprocess
through shell scripts, so no in-process import ever has to satisfy both pin sets. Env name
`instantmesh`; interpreter `/home/aubuntu/miniforge3/envs/instantmesh/bin/python`.

### Measurements

| | cold (first run) | warm |
|---|---|---|
| `hatsune_miku.png` (their example) | 725 s | **37 s** |
| `owl_0` + `owl_1` together | — | **69 s** |

**The cold number is almost entirely downloads.** Measured on disk after this run:

| repo | size | where |
|---|---|---|
| `sudo-ai/zero123plus-v1.2` | **5.2 GB** | `~/.cache/huggingface/hub/` |
| `TencentARC/InstantMesh` | **3.1 GB** | `~/.cache/huggingface/hub/` |
| `facebook/dino-vitb16` | 343 MB | `~/.cache/huggingface/hub/` |
| `u2net.onnx` (rembg) | 168 MB | `~/.u2net/` |
| | **≈ 8.8 GB** | |

Two things to be clear about, because an earlier draft of this section got both wrong:

- **It is ~8.8 GB, not ~2.5 GB.** (2.5 GB is *Wonder3D's* footprint, recorded earlier in this
  document; it was carried over by mistake. The cold run spent ~688 s downloading, which at
  2.5 GB would imply 3.6 MB/s — the number should not have survived a sanity check.)
- **Nothing lands in `InstantMesh/ckpts/`.** That directory is never created. `run.py` calls
  `hf_hub_download` without `local_dir`, so everything goes to `~/.cache/huggingface/hub/`, and
  rembg's model to `~/.u2net/`. Budget disk **outside** the repo accordingly.

Quote the warm numbers for runtime.

| run | torch allocated | torch reserved | `nvidia-smi` peak |
|---|---|---|---|
| smoke, 1 image (pre-reboot) | 20,417 MiB | 21,350 MiB | — *(NVML broken)* |
| both owls (pre-reboot) | 20,778 MiB | 21,862 MiB | — *(NVML broken)* |
| **both owls (post-reboot)** | 20,777 MiB | 21,958 MiB | **22,553 MiB** of 24,463 |

The last row is the one to quote: both figures come from **the same run**, so they are directly
comparable for the first time.

**The torch counters understate true GPU use by 595 MiB** (22,553 − 21,958), which is the CUDA
context plus non-torch allocations. That is 2.7%, and it confirms the "treat them as a floor"
caveat that the pre-reboot numbers carried. Run-to-run variance on the torch figure is small
(21,862 → 21,958 MiB, 0.4%).

**InstantMesh-large uses nearly the whole card: 22.0 GiB of 23.9 GiB, leaving ~1.9 GB.** That is
slightly *more* than Stage II's 21.5 GB, not less — an earlier draft said "about the same", which
understated it. It fits comfortably on its own, but there is no room to run it co-resident with
anything substantial, which is the constraint milestone 4 has to design around.

### `nvidia-smi` was broken during the first measurements — resolved

The first round of figures had to be taken without `nvidia-smi`, because every call failed:

```
Failed to initialize NVML: Driver/library version mismatch
NVML library version: 595.99
```

The loaded kernel module (595.71.05) and the NVML userspace library (595.99) disagreed — a driver
update had landed without a reboot. CUDA was **unaffected**; only NVML queries failed, with exit
18 and no output, so external VRAM sampling was impossible and the figures came from
`torch.cuda.max_memory_{allocated,reserved}` measured in-process instead.

**A reboot fixed it** (driver 595.99.02, kernel 7.0.0-44), and the run was repeated with both
probes active at once. That is the "post-reboot" row above, and it retires the caveat: the gap
between the in-process and whole-GPU figures is **595 MiB**, so the earlier numbers were honest
floors that understated true use by under 3%.

Worth keeping as a general lesson: a driver update without a reboot silently removes your only
external GPU instrument while leaving CUDA working, so results keep coming and look fine. If
`nvidia-smi` ever returns exit 18, reboot before trusting any memory figure — and prefer
measurements taken with both probes in the same process run.

### Output format — and what it means for Stage II

```
InstantMesh/outputs/instant-mesh-large/
  images/<name>.png    # the Zero123++ six-view grid
  meshes/<name>.obj    # + .mtl + a baked 1024x1024 texture .png  (--export_texmap)
  videos/<name>.mp4    # 120-frame turntable
```

`owl_1.obj` is 5.6 MB, `owl_0.obj` 4.6 MB.

Practical notes on `run.py`, for milestone 4:

- It accepts a **directory** and globs `png/jpg/webp` from it, which is why both owls ran in one
  load.
- **Both models are co-resident for the whole of Stage 1.** `pipeline.to(device)` is line 117 and
  `model.to(device)` — the reconstruction LRM — is line 130, *before* Stage 1 begins at line 156.
  The `del pipeline` at line 188 comes after the entire Stage-1 loop, so it only buys headroom for
  Stage 2. Peak is therefore **not** `max(Zero123++, LRM)`; it is both weight sets plus whichever
  stage's activations are larger. Do not size a co-resident milestone-4 configuration on the
  assumption that the two stages are serialised in memory — they are not.
- Input handling is fragile for anything but simple names: `os.listdir` is unsorted, only
  lowercase `.png/.jpg/.webp` match (no `.jpeg`, no uppercase), and the output name comes from
  `basename.split('.')[0]`, which truncates at the **first** dot. Harmless for `owl_0.png`, but
  the project's other concept images are named `*_clipdrop-background-removal.png`, and any two
  inputs sharing a prefix before their first dot will silently overwrite each other's mesh.

Unlike ThemeStation's `run.py`, InstantMesh's does **not** parse `CUDA_VISIBLE_DEVICES` and crash
when it is unset — it is a plain `torch.device('cuda')`.

**rembg never ran on our inputs — and that is better than it surviving.** The concern was real:
our concept images already had their backgrounds removed manually, so re-segmenting could have
eaten part of the subject. But `src/utils/infer_util.py:16-18` short-circuits:

```python
do_remove = True
if image.mode == "RGBA" and image.getextrema()[3][0] < 255:
    do_remove = False
```

Both owls are RGBA 512x512 with alpha extrema `(0, 255)`, so `do_remove` is `False` and
`rembg.remove` is skipped entirely. **`--no_rembg` is unnecessary for any already-transparent
input** — upstream guards it for you.

Two consequences worth carrying forward:

- The risk is **untested, not retired**. Any opaque/RGB input *will* go through rembg — including
  anything coming out of Stage I DreamBooth generation, which emits RGB. Milestone 4 has to
  re-check this the moment it feeds a generated concept image in.
- `run.py:166` still applies `resize_foreground(image, 0.85)` to every input that is not
  `--no_rembg`: it crops to the alpha bounding box, squares it and re-pads. So the image the
  model sees is **not** byte-identical to the file on disk even when rembg is skipped.

(`onnxruntime` is still a hard requirement despite this: `import rembg` is top-level at
`run.py:5` and `rembg.new_session()` runs unconditionally at `:158`.)

### Quality, and what it implies for Option A vs Option B

The front is strong — blue tunic, gold belt and yellow eyes all survive into the mesh — and the
silhouette is clean from every angle. **The back is a smooth, featureless brown surface**, which
is what single-image reconstruction gives when the input only shows the front.

That asymmetry is the whole point of what follows: repairing it is exactly what ThemeStation's
Stage II is for. Two observations for the milestone 4 decision:

- InstantMesh gives us a real mesh **with a baked UV texture map**, not vertex colours. Option A
  (`shape_init: "mesh:<path>"`) can consume that directly.
- Option B — refitting a Wonder3D-compatible instant-nsr-pl checkpoint from renders of the mesh —
  would discard that texture and spend training time rebuilding what we already have.

That points at Option A, but it is not settled: Option A does not inherit texture the way
`geometry_convert_inherit_texture: true` does from a checkpoint, and
`ThemeStation.on_fit_start()` still raises `"not implemented error"` when `shape_init` is set
([themestation.py:98-102](threestudio/systems/themestation.py#L98-L102)). Milestone 4 decides.

### Reproducing this

```bash
# env (see requirements-instantmesh-blackwell.txt for why each pin differs)
conda create -y -n instantmesh python=3.10
conda install -y -n instantmesh pip
conda install -y -n instantmesh -c nvidia cuda-toolkit=12.8
IMPY=~/miniforge3/envs/instantmesh/bin/python
$IMPY -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
$IMPY -c "import torch;al=torch.cuda.get_arch_list();s=torch.randn(1000,1000,device='cuda').sum().item();assert 'sm_120' in al and abs(s)>1.0,(al,s);print('OK',s)"
$IMPY -m pip install -r requirements-instantmesh-blackwell.txt
CUDA_HOME=~/miniforge3/envs/instantmesh TORCH_CUDA_ARCH_LIST="12.0" \
  $IMPY -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"

# run (weights download themselves on first use, ~8.8 GB, into ~/.cache and ~/.u2net)
git clone https://github.com/TencentARC/InstantMesh.git
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 $IMPY run.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20 \
  --save_video --export_texmap

# To reproduce the VRAM figures, go through the wrapper instead -- a bare run.py prints
# no memory number at all, so the figures above are otherwise unverifiable:
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 $IMPY ../scripts/instantmesh_vram_wrap.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20 \
  --save_video --export_texmap
```

[`scripts/instantmesh_vram_wrap.py`](scripts/instantmesh_vram_wrap.py) is committed precisely so
the numbers above are checkable; it reports `torch.cuda.max_memory_{allocated,reserved}` at exit.

Four separate network dependencies must stay alive for this to work, and **all four** are
Blocker-2 risks, not just the obvious two: `TencentARC/InstantMesh`, `sudo-ai/zero123plus-v1.2`,
`facebook/dino-vitb16` (the config's `encoder_model_name`) and rembg's `u2net.onnx`. The first
two were verified public and ungated on 2026-11-30; the other two downloaded successfully the
same day. Milestone 1 lost three weight repos to removal, so archiving all four somewhere the
team controls is worth doing before the report.

---

## Credits

- **ThemeStation:** Zhenwei Wang, Tengfei Wang, Gerhard Hancke, Ziwei Liu, Rynson W.H. Lau. [Project page](https://3dthemestation.github.io/) | [Paper](https://arxiv.org/abs/2403.15383)
- **InstantMesh:** [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh)
- **CRM:** [thu-ml/CRM](https://github.com/thu-ml/CRM)
- **Wonder3D**, **threestudio**, **Diffusers DreamBooth**, **Objaverse rendering:** see the original [README.md](README.md#acknowledgments)
