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

1. **Pick the model:** ~~InstantMesh or CRM (or both)~~ — **decided: InstantMesh.** Measured on 2026-11-30: ~35 s per image, outputs a mesh with a baked 1024x1024 UV texture map, peaking at **22,553 MiB of 24,463 (`nvidia-smi`, post-reboot)** — slightly above Stage II's 21.5 GB (console-recorded on the Nov 29 baseline run, not re-verifiable, see the Stage IV provenance note; milestone 5's sampled run of the InstantMesh-initialised Stage II measured 22,013 MiB, a lower bound, a 540 MiB difference, so "slightly above" holds against either), so there is under 2 GB of headroom (24,463 − 22,553 = 1,910 MiB) and nothing can run co-resident with it. See [Milestone 3](#milestone-3--instantmesh-standalone).
2. **Add a coarse-3D step that uses the new model:** run it on the background-removed concept image in `data/concept_images/` and save the output mesh. Keep Wonder3D as the default and add a `run.py` flag to choose the backend.
3. **Load the mesh into Stage II.** Options we are looking at:
   - **Option A: mesh → SDF initialization.** `ImplicitSDF` can already initialize from a mesh with `shape_init: "mesh:<path>"` ([implicit_sdf.py:163](threestudio/models/geometry/implicit_sdf.py#L163)). However, `ThemeStation.on_fit_start()` currently raises `"not implemented error"` when `shape_init` is set ([themestation.py:98-102](threestudio/systems/themestation.py#L98-L102)), so that guard needs to be addressed. Texture would not be inherited, so color would need to be learned or baked separately.
   - **Option B: fit a Wonder3D-compatible checkpoint from the mesh.** Train a short instant-nsr-pl / threestudio stage on renders of the InstantMesh/CRM mesh so the rest of the pipeline stays unchanged.

   _Evidence from milestone 3 (2026-11-30):_ InstantMesh emits a real mesh **plus a baked UV texture map**, which Option A can consume directly via `shape_init`, whereas Option B would discard that texture and spend training time rebuilding it. That leans Option A. It is not settled, because Option A does not inherit texture the way `geometry_convert_inherit_texture: true` does from a checkpoint, and the `on_fit_start()` guard still has to be dealt with either way.

   > **Decided 2026-11-30: Option B.** The lean above is **wrong**, and reading
   > `threestudio/systems/base.py:261-350` is what reversed it: Stage II restores colour from the
   > checkpoint's `model.texture` prefix via `material_convert_from`, which `shape_init` does not
   > provide, so Option A is the option that throws the texture away. Full reasoning in
   > [Milestone 4](#milestone-4--instantmesh-as-a-coarse-3d-backend).
4. **Update the rendering scripts** that read the coarse 3D (`run_coarse3d_video.sh`, `run_render_init_images.sh`) so the DreamBooth concept-prior step still gets its random views.
5. **Evaluate:** run the same concept images and reference models through the Wonder3D baseline and the new backend, then compare initial-3D quality, final-3D quality and runtime.

---

## Progress Tracker

### Milestones

- [x] Environment set up and the original pipeline runs end to end (Wonder3D baseline) — 2026-11-29, see [Original Experiment: Notes and Results](#original-experiment-notes-and-results)
- [X] Baseline results generated for our test set — `owl_1` done; `owl_0` and any further concept images still to run if time allows
- [x] New model installed and run on our concept images on its own - Using Instant Mesh — 2026-11-30, both owls in 69 s, see [Milestone 3 — InstantMesh standalone](#milestone-3--instantmesh-standalone)
- [x] New model added as a coarse-3D backend in `run.py` — 2026-11-30, `--coarse_3d_backend {wonder3d,instantmesh}`, see [Milestone 4 — InstantMesh as a coarse-3D backend](#milestone-4--instantmesh-as-a-coarse-3d-backend)
- [x] Stage II accepts the new initial 3D — 2026-12-01, **Option B**. Stage II (5000 steps, 1 h 53 min 55 s) was run to completion from the InstantMesh-derived checkpoint on `owl_1`; it ran unmodified and exported a textured mesh. This is a **hybrid** run — InstantMesh-initialised but still supervised by the Wonder3D-trained DreamBooth prior and contextual-loss targets — so it shows Stage II *accepts* the input, not that the result is better; see [Milestone 5](#milestone-5--stage-ii-runs-from-an-instantmesh-derived-checkpoint)
- [x] Rendering / DreamBooth steps work with the new initial 3D — 2026-12-02. Stage III (rendered init images, DreamBooth priors) and Stage IV were run to completion from InstantMesh-derived assets in two arms (1024 px and 256 px views); both exit 0. **Steps work; quality is not recovered.** Pre-registered result on `owl_1` (one seed): arm-1024 is no different from milestone 5's hybrid (+0.0008, 0.4 SE), arm-256 partially recovers (+0.0162, real) but is still 6.4 SE below the Wonder3D baseline; see [Milestone 6](#milestone-6--instantmesh-derived-dreambooth-priors-two-resolution-arms)
- [ ] Full pipeline runs end to end with the new backend
- [ ] Comparison against the Wonder3D baseline (qualitative + runtime)
- [ ] Final report / presentation


## Notes & Known Issues

- ~~**Possible path mismatch in the original code:** the "skip if coarse 3D exists" check at [run.py:79](run.py#L79) builds the path without `{suffix}`, but the paths at lines 93, 118 and 211 include it. For concept images named `*_clipdrop-background-removal.png`, the check may never find the existing checkpoint. We may fix this while reworking the step.~~ **Fixed in milestone 4:** every site now goes through the single `coarse3d_ckpt_path(obj_name, suffix, backend)` helper, so the skip-check and the consumers can no longer disagree.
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

Result: Stage II runs at **21.5 GB of 24 GB**. *(Console-recorded on the 2026-11-29 baseline run and no longer verifiable; see the provenance note under Stage IV. Milestone 5's instrumented run of the InstantMesh-initialised variant measured 22,013 MiB of 24,463, a whole-GPU `nvidia-smi` lower bound, which corroborates the magnitude. They are different runs, and the capacity conclusion stands either way.)*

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
| IV — DSD optimization (5000 steps) | final theme-aware 3D asset | **1 h 53 min 42 s** (1.36 s/it) | OK — console-recorded, log since overwritten, see the Stage IV provenance note; milestone 5's instrumented run trained for 1 h 53 min 55 s at 1.367 s/it, training bar to training bar, 1:53:55 against the baseline's 1:52:59, a 56 s (0.8%) difference over 5000 steps, so the figure is almost certainly accurate, it just cannot be re-derived |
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

**Stage IV.** Completed **5000 steps**, at a steady **1.36 s/it**, using **21.5 GB of
24 GB**, GPU pegged at 100% throughout. Training took **1:52:59**; the whole invocation, including
model loading and the final 180-view test render, was **113 min 42 s**.

> **Provenance of those figures.** Only the step count is still verifiable:
> `outputs/demo/owl_1/ckpts/epoch=0-step=5000.ckpt` carries `global_step` 5000 internally. The
> 1.36 s/it, 21.5 GB and timing figures were **recorded from the console during the 2026-11-29 run
> and cannot be re-verified**: `logs/owl_1.txt` (47,560 B) is *not* the training log. It holds only
> the baseline's later `--export_mesh` invocation (the 180-view `Predicting DataLoader` run and
> `Export assets saved to outputs/demo/owl_1/save`) and no training output at all, because
> `run.py:121` opens that file with mode `"w"` and the export run overwrote the training log
> (see the Milestone 5 reproduction blockers). An earlier version of this paragraph quoted a
> `5000/5000` progress string; no log has ever contained one.

Memory and iteration speed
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
(67 s + 6 min + 15 min 41 s + 113 min 42 s; the stage timings are console-recorded, see the provenance note below). Budget accordingly when comparing against an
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
- Stage II sits at 21.5 GB of 24 GB (baseline, console-recorded, see the Stage IV provenance note; milestone 5 measured 22,013 MiB for the InstantMesh-initialised run) and Stage III at ~23.7 GB. **Any new backend has to fit in what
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
slightly *more* than Stage II's 21.5 GB (console-recorded on the baseline run, see the Stage IV provenance note), not less — an earlier draft said "about the same", which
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

> **Milestone 4 decided: Option B**, and the reasoning above has the sign backwards. `shape_init`
> initialises geometry only; the texture Stage II inherits comes from a *second* conversion of the
> same checkpoint. Under Option A the baked texture is the thing that gets discarded. See
> [Milestone 4](#milestone-4--instantmesh-as-a-coarse-3d-backend).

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

## Milestone 4 — InstantMesh as a coarse-3D backend

> Run date: **2026-11-30**. Test case `owl_1`, mesh from milestone 3
> (`InstantMesh/outputs/instant-mesh-large/meshes/owl_1.obj`). This milestone makes
> `run.py --get_coarse_3d` able to produce its coarse-3D checkpoint from InstantMesh instead of
> Wonder3D, **without changing anything downstream of it**. Stage II, the DSD configs and all
> three render scripts are untouched. Artifacts in
> [results/milestone4-instantmesh-coarse3d/](../results/milestone4-instantmesh-coarse3d/).

### Headline

`run.py` now takes `--coarse_3d_backend {wonder3d,instantmesh}`, defaulting to `wonder3d`, and the
InstantMesh path produces a checkpoint that is **structurally identical** to the Wonder3D
baseline's: same state-dict keys, same tensor shapes, 7 `model.geometry.*` and 6 `model.texture.*`
entries, different weights. The two backends write to separate experiment directories, so the
baseline milestone 8 needs for comparison is never overwritten.

The approach is not the one the milestone-3 notes expected. **Reading the code reversed the
decision**, and that reversal is the main intellectual content of this milestone.

**This proves the mechanism on one asset. It is not a quality comparison** — that is milestone 8,
and it needs the full pipeline, which milestone 7 has to deliver first.

### Option A was the obvious approach, and the code rejected it

The plan recorded in milestone 3 was Option A: hand threestudio the mesh directly with
`shape_init: "mesh:<path>"`, which `threestudio/models/geometry/implicit_sdf.py` already
implements in full, and delete the `raise Exception` guard at
[themestation.py:98](threestudio/systems/themestation.py#L98). The argument was that InstantMesh's
baked UV texture is its advantage over Wonder3D, and that Option B — refitting a NeuS from renders
— would throw that texture away.

[`threestudio/systems/base.py:261-350`](threestudio/systems/base.py#L261-L350) says the opposite.
Stage II performs **two** conversions from the same instant-nsr-pl checkpoint, not one:

| config key | state-dict prefix | what it restores |
|---|---|---|
| `geometry_convert_from` | `model.geometry` | the SDF hash encoding + MLP |
| `material_convert_from` | `model.texture` | the `neural-radiance-material` colour field |

[configs/theme-station-optimization.yaml](configs/theme-station-optimization.yaml) marks **both**
required (`???`). `shape_init` satisfies neither. It fits an SDF to a mesh and says nothing at all
about colour, so under Option A the material network would initialise randomly and **all of
InstantMesh's baked texture would be discarded** — precisely the one thing InstantMesh does better
than Wonder3D. Option A is rejected on merit, not on difficulty.

So the chosen approach is Option B: render the InstantMesh mesh into the six-view orthographic
directory that `instant-nsr-pl` already consumes, then run the **unchanged** fit on it.

```
concept image ──(instantmesh env)──> textured .obj + .mtl + 1024² texture .png
                                          │
                                          ▼
                      (themestation env) ortho view renderer
                                          │
                        6 × {rgb, normals+mask, masked_colors}
                                          ▼
              instant-nsr-pl launch.py  ← UNCHANGED → epoch=0-step=5000.ckpt
                                          ▼
                       Stage II / DSD / configs  ← ALL UNCHANGED
```

**B is not a retreat to compatibility.** instant-nsr-pl currently fits six *independently sampled*
diffusion images that disagree with each other, at 256×256, with *predicted* normals. Fed renders
of a finished mesh it gets views that are mutually consistent by construction, at 1024×1024, with
*exact* normals. Same container, strictly better contents. Compare
`ortho_views_wonder3d_baseline.png` with `ortho_views_instantmesh_rz-90.png` in
[results/milestone4-instantmesh-coarse3d/](../results/milestone4-instantmesh-coarse3d/): in the
Wonder3D set the owl's tilt and proportions drift from view to view; in the rendered set every
view is the same object.

There is a third option, deliberately not taken. **Option C** would write the two state dicts
directly — fit the SDF to the mesh's ground-truth SDF with `pysdf` (already a dependency, already
used by `initialize_shape()`), and fit the colour MLP to texture samples. That removes the ~5 min
fit entirely and is more faithful than fitting through renders. It is custom code written against
two hard-coded state-dict prefixes, and it is only worth writing once there is a working
end-to-end run to check it against. Revisit after milestone 7.

### The frame conventions, measured rather than assumed

The two systems do not agree about which way the subject faces, and neither documents it. Both
were decoded from code on this machine.

**Target frame** (Wonder3D / instant-nsr-pl), from
`Wonder3D/instant-nsr-pl/datasets/fixed_poses/`. The pose files are OpenGL world→camera matrices;
decoding camera centres as `C = -Rᵀt`:

| pose file | camera centre | meaning |
|---|---|---|
| `000_front_RT.txt` | `(0, -1.3, 0)` | **front = −Y** |
| `000_right_RT.txt` | `(+1.3, 0, 0)` | **right = +X** |

so the target frame is **Z-up, front −Y, right +X** — the Blender/Objaverse convention.

**Source frame** (InstantMesh), from
[`InstantMesh/src/utils/camera_util.py:47-59`](InstantMesh/src/utils/camera_util.py#L47-L59):
cameras are placed at `x = r·cos(az)·cos(el)`, `y = r·sin(az)·cos(el)`, `z = r·sin(el)` with
`up_world = (0,0,1)`, and the six Zero123++ views run azimuth 30…330 relative to an input view at
azimuth 0, which sits at `(+r, 0, 0)`. So InstantMesh is **Z-up, front +X**.

Measuring `owl_1.obj` (42,962 verts) agrees that Z is the up axis:

```
axis 0 (X)  extent 1.157
axis 1 (Y)  extent 1.236
axis 2 (Z)  extent 1.997   ← the owl's height; the binding extent
```

Both frames are Z-up, so the correction is a single rotation about Z taking `+X → −Y`:
**`Rz(-90°)`, i.e. `(x, y, z) → (y, -x, z)`.**

### The rotation sign was settled by looking, not by reasoning

`Rz(-90°)` and `Rz(+90°)` differ by 180°, and arguing about azimuth handedness does not
distinguish them — it only produces a confident answer that is wrong half the time. We rendered
`owl_1` at both signs and compared against the concept image. Both contact sheets are committed:

- **`ortho_views_instantmesh_rz-90.png`** — the `front` view shows the owl's face, blue vest and
  gold belt, matching `data/concept_images/elevation_20/owl_1.png`. **This is the sign we use.**
- **`ortho_views_instantmesh_rz+90.png`** — the `front` view shows the owl's back, and the `back`
  view shows its face. Clearly wrong.

The `-90°` set is also internally consistent: in `right` the owl's face points to image-left, in
`left` it points to image-right, which is what the `+X` and `−X` camera placements require.

One trap worth recording, because an early draft of the design note fell into it: left and right
**cannot** swap independently of front and back. That would be a reflection, and no rotation about
Z produces one. A mirrored view set means a mirrored mesh — a different failure with a different
cause. The only discriminator between the two candidate signs is front-versus-back identity.

### Framing: the subject must span 1.5 world units

`get_ortho_ray_directions_origins` in
[`Wonder3D/instant-nsr-pl/models/ray_utils.py:25-37`](Wonder3D/instant-nsr-pl/models/ray_utils.py#L25-L37)
builds ray origins as `((i/W) - 0.5) * 2`, so the orthographic frame spans exactly **2 world
units**. Measuring the alpha bounding box of the Wonder3D baseline's own 256×256 views for `owl_1`:

| view | alpha bbox | fraction of frame |
|---|---|---|
| front | x [64,191], y [32,223] | w 0.500, **h 0.750** |
| right | x [71,192], y [32,222] | w 0.477, **h 0.746** |
| back  | x [64,191], y [32,223] | w 0.500, **h 0.750** |

192/256 = **0.750** — the `cropsize-192` convention the baseline's output directory is named
after. Two world units × 0.750 means the subject must span **1.5 world units**, centred on the
origin. For `owl_1` that is a scale of `1.5 / 1.997 = 0.751`.

The renderer's `--verify` pass measures its own output: **0.7500 on all six views**.

**0.75 is the owl's number, not a universal one.** `canonicalize_vertices` scales the *largest*
bbox extent to 1.5, while the rendered height is the *Z* extent (world Z is every camera's up
axis). Those coincide only for a taller-than-wide subject — the owl, whose Z extent of 1.997 is
its largest. A wider-than-tall subject (this repo already has candidates, e.g.
`data/concept_images/elevation_0/fantastical_diorama_{0,1}.png`) is scaled by its X or Y extent
and *correctly* renders shorter. So `render_ortho_views` returns the fraction computed from the
canonicalised mesh (`expected_height_fraction` = Z extent / 2 world units) and `--verify` checks
against **that**, printing it as `expected height fraction:`. `verify_view_dir`'s 0.75 default is
kept only for the baseline-framing case; an earlier version hard-coded it, which would have
rejected a perfectly good render of a wide subject — and, because of the `run_bash` hazard below,
reported that rejection as success.

### Normals are stored in the *front* camera's frame, not each view's own

`Wonder3D/instant-nsr-pl/datasets/ortho.py` loads normals with `normal_system='front'`. Working
that through, for a PNG value `n_png` and the front pose's OpenGL rotation `R_front`:

```
n_world = R_frontᵀ · n_png      ⇒      n_png = R_front · n_world
```

The two OpenGL↔OpenCV `diag(1,-1,-1)` flips appear twice and cancel. So **every one of the six
normal maps stores world normals rotated into the front camera's frame**, not into its own camera
frame. This matches how Wonder3D's diffusion emits normals in a canonical frame, and it means the
renderer must *not* write per-view camera-space normals. Getting this wrong produces a fit that
converges to something plausible-looking and subtly wrong, which is the worst failure mode
available.

### What it produces, and what it cost

There were **two** runs of `owl_1` on 2026-11-30, and the figures below name which one each came
from, because they are not interchangeable:

- **run 1** (≈20:59 → 21:08) — the first end-to-end run on this machine, i.e. a **cold** run:
  `nerfacc`'s CUDA extensions had not been JIT-compiled yet.
- **run 2** (≈21:25 → 21:30) — the VRAM re-measurement through
  [`scripts/launch_vram_wrap.py`](scripts/launch_vram_wrap.py), same config, now **warm**: the JIT
  output was cached from run 1.

| | value | from | how measured |
|---|---|---|---|
| render resolution | **1024×1024** | both | — |
| NeuS training (5000 it) | **4 min 52 s** (292 s) | run 1 | instant-nsr-pl's own progress bar, ~17 it/s |
| whole script, **cold** | **8 min 58 s** (538 s) | run 1 | wall clock, `scripts/run_coarse3d_instantmesh.sh` |
| whole script, **warm** | **328 s** | run 2 | wall clock around the launch and the `PEAK_` line |
| first-run CUDA JIT cost | **≈3 min 30 s** (538 − 328 s) | difference | see the caveat below |
| final test PSNR | **26.08** | run 1 | instant-nsr-pl's own test metric |
| checkpoint keys | 7 `model.geometry.*`, 6 `model.texture.*` | run 1 | compared against the baseline ckpt |

On the warm run the whole script costs about **36 s** more than the training itself: the render
step plus process startup. **On a cold run it costs ~3.5 min more than that**, and that extra time
is `nerfacc`/nvdiffrast JIT-compiling CUDA at import — the very thing reproduction blocker #1
below is about. An earlier draft of this table paired run 1's fit time with run 2's script time and
reported only the 36 s, which quietly deleted the cold-start cost from the writeup.

Two caveats on the ≈210 s residual. Run 1's span was measured from the shell (render + verify +
startup + 5000 it + test + mesh export), while run 2's was stamped around the launch and the
`PEAK_` line, so it may exclude part of the trailing test/export; and the JIT compile was not
timed in isolation. First-run JIT is the known dominant cause, not a fully attributed one. Anyone
who needs the exact number should time `import nerfacc` with `~/.cache/torch_extensions` moved
aside.

Against the Wonder3D baseline's **67 s multi-view + ~6 min fit**, and milestone 3's **~35 s** for
InstantMesh mesh generation, the two coarse-3D paths come out close to each other — and milestone 1
already established that **Stage IV dominates end-to-end runtime by an order of magnitude**, so
none of this moves the total much. Speed is not the argument for this backend; the quality of the
mesh Stage IV starts from is, and that is milestone 8's to measure, not this one's.

**The renders are 1024×1024 where Wonder3D's were 256×256.** 256 was Zero123++'s diffusion
resolution, not a limit of instant-nsr-pl, and nothing in the fit cares. We take the higher
resolution because it is free.

The turntable (`turntable_coarse_instantmesh.mp4`, and `turntable_contact_sheet.png` for a view at
a glance) shows an upright, closed, correctly proportioned and correctly oriented owl: face
forward at 0°, blue vest and gold belt intact, silhouette clean from every angle. The back is a
smooth featureless brown, which is what milestone 3 already measured in the InstantMesh mesh
itself — the fit reproduced its input, which is the correct behaviour. Repairing that back is
Stage II's job.

### VRAM, and three things not to misread about it

Measured with [`scripts/launch_vram_wrap.py`](scripts/launch_vram_wrap.py) (a sibling of milestone
3's `instantmesh_vram_wrap.py`) reporting torch's counters in-process, alongside a whole-GPU
`nvidia-smi` sampler at 1 s:

| probe | peak | what it means |
|---|---|---|
| `torch.cuda.max_memory_allocated` | **2,772 MiB** | the actual live tensors |
| `torch.cuda.max_memory_reserved` | **15,686 MiB** | the caching allocator's pool |
| whole-GPU `nvidia-smi`, 1 s sampling | **≥ 15,607 MiB** | **a floor, not a peak** — see (a) |

**(a) The `nvidia-smi` figure is a lower bound, and we can prove the sampler missed the peak.** It
reads *below* torch's own reserved figure, which is impossible for a true whole-GPU peak: whole-GPU
use must exceed reserved plus the CUDA context, which milestone 3 measured at 595 MiB on this
machine. At 1 s sampling it simply did not catch the moment. Quote it as **"≥ 15,607 MiB, 1 s
sampling, lower bound"** and nothing stronger.

**(b) Comparing 15,686 MiB against this project's earlier ~21 GB figures is an assumption, not a
measurement.** Nothing in this milestone establishes how those earlier figures were taken, so we
cannot claim like-for-like. It *looks* like headroom. Do not write it up as headroom without
re-measuring both with the same probe.

**(c) The honest framing: reserved is the footprint on this card; allocated is the true need.** The
5.7× ratio between them is caching-allocator growth driven by variable-size ray-sampling tensors,
and the allocator grows to fill what is free — so reserved depends on how much memory was available
and is an **upper bound** on what the run requires, not a requirement. Only 2.8 GiB of tensors are
ever live, so a smaller card would plausibly still run this fit — but that is an inference from how
the allocator behaves, not something we measured, and it should be tested before anyone relies on
it.

### Reproducing this

```bash
# 1. mesh (instantmesh env). ONE image, which is what run.py does -- InstantMesh accepts a
#    directory too (milestone 3 passed one) and then generates a mesh for every image in it.
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/instantmesh/bin/python run.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20/owl_1.png \
  --export_texmap        # run.py does not pass --save_video; add it if you want the preview

# 2. render + fit (themestation env)
#    NOTE: putting the env's bin FIRST on PATH is required, not cosmetic -- see below
cd /path/to/repo
PATH=~/miniforge3/envs/themestation/bin:$PATH PYTHON=python \
  scripts/run_coarse3d_instantmesh.sh owl_1 0 30000 \
  InstantMesh/outputs/instant-mesh-large/meshes/owl_1.obj

#    Re-running this for a scene that has already been fitted REFUSES (exit 3) and tells you
#    which exp dir to remove. Lightning does not overwrite an existing exp dir's checkpoint: a
#    second fit lands as epoch=0-step=5000-v1.ckpt, which nothing reads, so an unguarded re-run
#    would leave every consumer on the FIRST fit's geometry. The view directory, by contrast,
#    is genuinely overwritten in place.

# or through the pipeline driver, which does both (mesh generation included):
python run.py --test_img_dir data/concept_images/elevation_20 --obj_name owl_1 \
  --gpu_ids 0 --get_coarse_3d --coarse_3d_backend instantmesh \
  --task_name demo --seed 42 --port 30000
```

The renderer is also runnable on its own, with no neural network loaded — though it still
**requires a CUDA GPU**, because it rasterises with nvdiffrast (`RasterizeCudaContext`). It loads
no model weights and needs ~nothing in VRAM, but it will not run on a CPU-only machine:

```bash
python scripts/instantmesh_ortho_views.py --obj <mesh.obj> --out-dir <dir> --verify
# --resolution 1024, --z-rotation-deg -90 are the defaults
```

#### Three things that will block a reproduction

1. **`nvcc` must be on `PATH`, and the env's must come first.** Setting `PYTHON=` alone is not
   enough. `nerfacc` JIT-compiles CUDA at *import* time using the **first `nvcc` on `PATH`**, and
   `/usr/bin/nvcc` on this machine rejects `compute_120` (Blackwell `sm_120`). The env's `bin`
   directory has to lead `PATH` so the in-env CUDA 12.8 toolkit is the one found. This is the same
   family of trap as the baseline's Blocker 3: it surfaces as a JIT compile failure during
   `import`, nowhere near the code that caused it.

2. **`scripts/run_coarse3d_instantmesh.sh` is git-ignored** by the bare `*.sh` rule at
   `.gitignore:269`, so committing it needs `git add -f scripts/run_coarse3d_instantmesh.sh`. The
   `.gitignore` already documents this escape hatch on the line above the rule; it is easy to miss
   that a new script silently never got committed.

3. **The InstantMesh mesh is not bit-reproducible, and seeding does not fix it.**
   `InstantMesh/run.py` **does** seed — `--seed`, default 42, passed to `seed_everything` — yet
   repeated runs produced meshes of different sizes: two runs of `owl_1` gave 5,609,376 B and
   5,623,298 B. Since sampling *is* seeded, the residual non-determinism is
   in the CUDA kernels, not in the noise. Anyone reproducing the milestone-8 comparison needs to
   know that two runs of the "same" configuration do not give the same mesh, and therefore do not
   give the same coarse-3D checkpoint. Compare distributions or fix a single mesh and reuse it;
   do not expect byte equality.

   (An earlier project note attributed this to Zero123++ "taking no seed". That was wrong — the
   seed is there and is used.)

#### A debugging hazard inherited from ThemeStation: `run_bash` ignores exit codes

[`run_bash()` in run.py](run.py#L24-L40) `Popen`s the shell command, streams its output, and
**never inspects `process.returncode`**. Every one of the eight pipeline stages goes through it, so
**a stage that fails still gets its "… generated!" success line printed, and `run.py` moves on to
the next stage.** Nothing in the pipeline distinguishes a completed stage from a crashed one; the
only signal is the stage's own text in the log and whether its output file actually exists.

This is not hypothetical — it is how a real defect in this milestone stayed invisible. `run.py`
originally invoked `scripts/run_coarse3d_instantmesh.sh` with `sh`, and `/bin/sh` on this machine
is **dash**, which rejects the script's `set -o pipefail`:

```
$ sh scripts/run_coarse3d_instantmesh.sh
scripts/run_coarse3d_instantmesh.sh: 16: set: Illegal option -o pipefail
```

The script died in milliseconds, before even its usage check, and `run.py` printed
`Coarse3D model of owl_1 generated!` and went on to render a video of a checkpoint that was never
written. Fixed by invoking it with `bash` (the script's own shebang, and what the recipe above
uses); `tests/test_instantmesh_ortho.py` now asserts on the composed command string, since a shell
command assembled in Python is the one kind of code no import check or type checker catches.

`run_bash` itself is **deliberately left alone**: making it raise on a non-zero exit would change
the failure behaviour of all eight stages at once, well beyond this milestone's scope. It is
recorded here instead, because anyone debugging this pipeline needs to know that *success messages
mean nothing*. Check for the artifact, not for the message.

### What this milestone deliberately does not do

**Backend isolation stops at the coarse-3D stage.** The two backends get separate experiment
directories (`mesh-ortho-{obj}` vs `mesh-ortho-instantmesh-{obj}`) via the new
`coarse3d_ckpt_path(obj_name, suffix, backend)` helper in `run.py`, so the baseline checkpoint
survives. Downstream, three things still collide between backends and **will overwrite each other**:

- `outputs/rendered_init_images/{obj_name}/`
- `outputs/coarse-3d-model-video/{obj_name}/` — the coarse-3D turntable, rendered right after the
  fit at [run.py:147](run.py#L147), which passes a bare `obj_name`. (Task 4's manual run sidestepped
  this by passing the tag `owl_1_instantmesh` by hand; `run.py` does not.)
- the DreamBooth checkpoint directories

All three are keyed on `obj_name` alone. **Deferred to milestone 7**, where the full pipeline runs
and the problem actually bites.

The tempting fix is an anti-goal: **do not tag `obj_name` with the backend.** `run.py` derives the
DreamBooth prompt from it by stripping numeric segments
(`" ".join(x for x in obj_name.split("_") if not x.isnumeric())`), so `owl_1_instantmesh` silently
becomes the prompt *"a 3d model of sks owl instantmesh"*. The isolation has to happen in the output
paths, not in the asset name.

Two more things left alone on purpose:

- **`datasets/ortho.py:189` hardcodes six `view_types`** although `fixed_poses/` ships **nine** —
  there are `back_left`, `back_right` and `top` poses sitting unused. Our renderer could produce
  all nine, and three extra consistent views (one of them from above, where single-image
  reconstruction is weakest) is a real improvement. Not taken here because it modifies shared
  baseline code, which would make the milestone-8 comparison no longer be against the baseline we
  measured.
- Stage II, `themestation.py:98`, the DSD configs and `implicit_sdf.py` are untouched. The whole
  point of Option B is that they do not need to change.

### Tests

`tests/test_instantmesh_ortho.py` has **36 tests** covering the renderer's transform, framing and
output layout, the shell command `run.py` composes for this backend, the `--coarse_3d_backend`
default and its forwarding through `--run_batch`, and a `bash -n` parse of
`scripts/run_coarse3d_instantmesh.sh`. The repo had no test infrastructure at all before this, so
`conftest.py` and a `pytest<9` pin in `requirements-blackwell.txt` are new too. Neither conda env
shipped `pytest`.

**Run it from the repo root** — `FIXED_POSES` and the `scripts.` / `run` imports are resolved
relative to the working directory (via `conftest.py`), so the suite is cwd-dependent:

```bash
cd /path/to/repo && python -m pytest tests/ -q
```

Tests needing a CUDA GPU skip without one; the nine that need the InstantMesh owl mesh skip when
`InstantMesh/` (git-ignored) is absent, as on a fresh clone, and so does the checkpoint-contract
test until the fit has been run.

---

## Milestone 5 — Stage II runs from an InstantMesh-derived checkpoint

> Run date: **2026-12-01**. Test case `owl_1`, from the milestone-4 checkpoint
> `Wonder3D/instant-nsr-pl/exp/mesh-ortho-instantmesh-owl_1/ckpts/epoch=0-step=5000.ckpt`.
> Artifacts in [results/milestone5-stage2-instantmesh/](results/milestone5-stage2-instantmesh/).

### Headline

Stage II (Dual Score Distillation, 5000 steps) **ran to completion** from the InstantMesh-derived
checkpoint, exited 0, wrote a checkpoint, a 180-view test render and a textured mesh export
(79,136 vertices, 158,268 faces), with **0 tracebacks** in the log. Stage II needed no code change,
which is what milestone 4's Option B was designed to achieve.

The progress bar prints `5000it` with **no total**, so the string `5000/5000` never appears in this
run's log. The completion evidence is this line:

```
Epoch 0: : 5000it [1:53:55,  1.37s/it] [INFO] `Trainer.fit` stopped: `max_steps=5000` reached.
```

### What this does and does not prove

**This is a hybrid, not a clean backend swap, and it is not milestone 8's comparison.** Approach A
changed *only* the coarse 3D. Everything else Stage II consumes is still the Wonder3D baseline's:

- The **DreamBooth concept prior** (`dreambooth/ckpt/base_model/owl_1_text/checkpoint-300` and
  `dreambooth/ckpt/reference_model_elevation_rand/owl_1/checkpoint-150`) is the baseline's, trained
  on **Wonder3D renders**.
- The **contextual loss** (`lambda_contextual_rgb: 100`) consumes Wonder3D-derived targets at
  runtime, from `outputs/rendered_init_images/owl_1/` and
  `dreambooth/data/img2img_20views/owl_1_text/`.

So this run is **InstantMesh-initialised but Wonder3D-supervised**. It shows that Stage II
*accepts* the new initial 3D and finishes. It does **not** show that the result is better or worse
than the baseline, because the supervision that shapes the output is unchanged and the one
variable that did change is a single seed on a single asset. A clean comparison needs the
DreamBooth prior and the contextual-loss targets regenerated from the InstantMesh renders, which
is milestones 6-7 and the comparison itself is milestone 8.

**What the contact sheet contains.** `turntable_contact_sheet_instantmesh_vs_wonder3d_baseline.png`
shows camera indices 0, 30, 60, 90, 120 and 150 of the 180-view `it5000-test` render, taken from
this run (left) and the Wonder3D baseline run (right), with the identical index set and therefore
the same camera for both (the camera is the same, but the two assets sit at visibly different
azimuths, roughly 15-30 degrees and consistent across the sweep, so matched indices are **not**
matched views and cells should not be read as the same view); each cell is RGB beside its normal map. **No quality comparison is drawn
here.** The two runs differ in more than the backend (the supervision is the baseline's in both),
and it is one asset from six indices; the comparison, with matched supervision, is milestone 8.

### The `strict=False` hole, and the test that guards it

Stage II restores geometry and colour from the checkpoint in `threestudio/systems/base.py`, and
there are **two** silent-failure paths in the colour (material) load:

1. `base.py:335` rewrites `material_convert_from: same_as_geometry` to `geometry_convert_from`
   before loading. This is why the run's `outputs/instantmesh/owl_1/configs/parsed.yaml` shows the
   literal `material_convert_from: same_as_geometry` rather than a path: benign, both
   `model.geometry` and `model.texture` come from the one InstantMesh-derived checkpoint (its
   `geometry_convert_from` is the milestone-4 path above, and `cmd.txt` records it).
2. `base.py:343-348`: if the `model.texture` prefix yields **zero keys**, the code silently retries
   with `module_name="material"`, and the following `load_state_dict(..., strict=False)` swallows
   whatever that returns. **Two chances to end up with a randomly-initialised colour field, and
   no error on either.**

`tests/test_stage2_accepts_instantmesh.py` guards both by asserting, on the real checkpoints, that
the texture prefix has **exactly 6 keys** (and geometry 7), that key sets and shapes equal the
baseline's, and that at least one weight tensor differs from the baseline's. The "exactly 6"
assertion is load-bearing against the second path above: without it a checkpoint with a renamed
prefix would load, train and export with a random colour field. The log shows both
`Initializing geometry from a given checkpoint` and `Initializing material from a given
checkpoint`.

**Direct observational proof that both loads worked.** The key-count tests are inference. The
direct evidence is `outputs/instantmesh/owl_1/save/it0-0.png`, written at 12:34:09, 32 s after
launch and **before any optimisation step**: a fully formed textured owl (blue tunic, gold belt
and clasp, brown feather markings) beside a coherent normal map. A randomly-initialised SDF and
colour field cannot produce that image, so both `model.geometry` and `model.texture` transferred.
[`step0_validation_instantmesh_vs_wonder3d_baseline.png`](results/milestone5-stage2-instantmesh/step0_validation_instantmesh_vs_wonder3d_baseline.png)
places it above the baseline's own `it0-0.png`, which is visibly a different owl.

### Timing and memory

Every figure names its run. There is one Stage II run of the InstantMesh-initialised asset; the
baseline figures are milestone 1's.

| | value | from |
|---|---|---|
| wall clock, launch to exit | **1 h 56 min 48 s** (7008 s), 12:33:37 to 14:30:25 | this run; archived in `results/milestone5-stage2-instantmesh/`: `run_start_epoch_instantmesh_stage2_run.txt` (1796146417), `run_end_epoch_instantmesh_stage2_run.txt` (1796153425), difference 7008 s, and `run_end_instantmesh_stage2_run.txt` (exited with code 0). Local originals: `logs/milestone5-instantmesh/run-{start,end}.*` |
| Stage II training, 5000 steps | **1:53:55**, mean **1.367 s/it**, final reported 1.37 s/it | this run's progress bar |
| 180-view test render | 8 s (20.7 it/s) | this run's log (`Testing DataLoader`) |
| mesh export, 180-view prediction plus xatlas UV unwrap, texture export and UV padding | 1 min 13 s (the prediction loop alone ran at 289.8 it/s) | this run's log (`Predicting DataLoader`); the figure comparable to the baseline's export row |
| baseline Stage IV, whole invocation (training 1:52:59 plus model loading and test render) | 1 h 53 min 42 s (1.36 s/it) | milestone 1, recorded from the console; its log was later overwritten, see the provenance note under Stage IV |
| mesh export | 79,136 vertices / 158,268 faces; `model.obj` 16,257,632 B, `texture_kd.jpg` 437,458 B | this run |

Training time is the same to within noise as the baseline's (training bar to training bar, 1:53:55 vs 1:52:59, 56 s or 0.8%; 1.37 vs 1.36 s/it; the baseline figure is console-recorded, see the Stage IV provenance note): swapping the
coarse 3D does not change Stage II's cost. Final losses at step 4999 (from `csv_logs` metrics):
vsd 310.43, lora 0.1124, vsd_ref 18.03, lora_ref 0.1992, sparsity 0.2466, opaque 0.00823,
normal_consistency 0.01401. There is no baseline loss column here to compare them against, so they
are recorded, not interpreted.

**VRAM: a floor, not a peak.** The whole-GPU `nvidia-smi` sampler
([`scripts/sample_gpu_memory.py`](scripts/sample_gpu_memory.py), 10 s interval) reported
**22,013 MiB** (710 samples, max gap 13 s, 0 poll failures, coverage 99.6%).
This is a **lower bound**: polling misses short-lived maxima between samples, and the figure is
whole-GPU so it also includes the CUDA context and any other process. Both biases act at once.
The pre-flight run read 21,393 MiB. Do not compare it to a torch-counter figure; milestone 4
already showed `nvidia-smi` reading *below* torch's own reserved counter. The sampler started
about two minutes before the real run (it spanned a failed first launch), so its span
(12:31:56 to 14:30:37) is longer than the 7008 s run; that cannot affect a maximum. Raw samples:
[`vram_samples_instantmesh_stage2_run.txt`](results/milestone5-stage2-instantmesh/vram_samples_instantmesh_stage2_run.txt)
(1 header line plus 710 samples).

### Reproducing this

```bash
export CUDA_VISIBLE_DEVICES=0
python run.py --get_optim_3d --export_mesh --coarse_3d_backend instantmesh \
  --obj_name owl_1 --test_img_dir data/concept_images/elevation_20 \
  --input_image_elevation_offset 20 --task_name instantmesh \
  --log_root ./logs/milestone5-instantmesh --gpu_ids 0 --seed 42 --port 29517
```

#### Four things that will block or corrupt a reproduction

1. **`--log_root` must be set. This has already cost us the baseline's training log.**
   [`run.py:121-123`](run.py#L121) opens `{log_root}/{obj_name}.txt` with mode `"w"`. With the
   default `./logs` that is `logs/owl_1.txt`. The baseline's later `--export_mesh` invocation
   **already overwrote** its Nov 29 training log this way: `logs/owl_1.txt` (47,560 B) now holds
   only the export run and the training evidence is gone. This run escaped because training and
   export ran in one invocation (`--get_optim_3d --export_mesh`) and it used a separate
   `--log_root`, writing `logs/milestone5-instantmesh/owl_1.txt`. Always pass a fresh `--log_root`
   per invocation, including export-only reruns.
2. **The concept-image directory must be `elevation_20` and `CUDA_VISIBLE_DEVICES` must be
   exported.** `run.py` overrides `--input_image_elevation_offset` from the directory name
   whenever its last underscore-separated token is numeric, so `elevation_0` with an explicit
   `20` silently gets 0. `run.py:511` also calls `os.environ.get("CUDA_VISIBLE_DEVICES").split(",")`
   unguarded: the first launch of this run died instantly with `AttributeError: 'NoneType' object
   has no attribute 'split'` (log kept as `logs/milestone5-instantmesh/run-attempt1-failed.txt`),
   and `--gpu_ids` is an *index into* that variable, not a physical GPU id.
3. **`--run_batch` injects `--remove_dreambooth_ckpt`** into every child
   ([`run.py:436`](run.py#L436)), which deletes the DreamBooth checkpoints after inference
   ([`run.py:335`](run.py#L335)). Those are the baseline's priors and this run needs them
   intact, so we ran a single object directly rather than through `--run_batch`.
4. **`run_bash()` swallows exit codes** (see milestone 4). A crashed stage still prints its
   success line. The evidence for this run is the artifacts and the `max_steps=5000` line, not the
   messages.

Also: **do not tag `obj_name` with the backend** (for example `owl_1_instantmesh`). `run.py` derives
the DreamBooth prompt from it, so it silently becomes "a 3d model of sks owl instantmesh". Backend
separation is carried by `--task_name instantmesh` (output root `outputs/instantmesh/`).

### What this milestone deliberately does not do

It does not retrain DreamBooth or regenerate the contextual-loss targets from InstantMesh renders,
does not touch the baseline's `outputs/demo/owl_1/`, and draws no backend quality comparison —
though the finished asset is visibly worse than the baseline's, and the way it degrades over
training is recorded in [Next steps](#next-steps--the-azimuth-offset-investigated-2026-12-01-not-the-cause). That is an observation
about this run's own trajectory, not a verdict on either backend. It leaves two things in
place for the owner to dispose of; nothing here deletes them. If wanted:

```bash
rm -r outputs/m5-preflight   # 558 MB, pre-flight scratch from this milestone
rm Wonder3D/instant-nsr-pl/exp/mesh-ortho-instantmesh-owl_1/ckpts/epoch=0-step=5000-v1.ckpt   # 102,763,817 B (98 MiB), stale, Nov 30 21:30, from milestone 4 and not read by anything
```

---

## Next steps — the azimuth offset (investigated 2026-12-01: **not the cause**)

Milestone 5's InstantMesh-initialised asset came out visibly worse than the baseline, and the
suspected cause was a residual rotation left by the ortho-view canonicalisation, which would
misalign every per-view contextual-loss target. **That hypothesis was measured and refuted.**
The canonicalisation is correct and must not be changed on this evidence.

### The observation that prompted it

Comparing the same validation camera across the run (`outputs/instantmesh/owl_1/save/it{N}-0.png`):

| step | what the render shows |
|---|---|
| 0 | clean and sharp — defined eyes and beak, crisp blue tunic, gold belt and clasp |
| 1000 | already degrading — eyes going indistinct, scale-like noise over the belly |
| 5000 | face largely collapsed, heavy scale artifacts, tunic washed to pale brown |

The coarse 3D was not the problem: DSD took a good initialisation and made it worse, starting
within the first 1000 steps, for the same compute as the baseline (56 s apart over 5000 steps).

### Measurement 1 — azimuth offset is 5.6 deg, not 15-30 deg

An eyeball reading of the contact sheet suggested the two assets sat 15-30 deg apart. Measured
properly, they do not.

Both characters are approximately bilaterally symmetric, and the sagittal plane contains the
front axis. Finding that plane on each of the two **coarse** marching-cubes fits — which share
one world frame, both being instant-nsr-pl fits under the same `fixed_poses` convention — gives
each asset's orientation directly ([`scripts/measure_azimuth_offset.py`](scripts/measure_azimuth_offset.py)):

| asset | symmetry-plane normal, from +X |
|---|---|
| Wonder3D coarse fit | **−23.50 deg** (sd 0.00) |
| InstantMesh coarse fit | **−29.05 deg** (sd 0.10) |
| **relative offset** | **−5.55 deg** (combined sd 0.10) |

**Provenance caveat.** `scripts/measure_azimuth_offset.py` reads `it5000-mc192.obj`, which belongs to the *second* of two coarse fits, while milestone 5's Stage IV trained from `epoch=0-step=5000.ckpt` (the first). The protected-path manifest showed they are genuinely different files (identical size 102,763,817 B, different digests). So the −5.55 deg describes a sibling of the mesh DSD actually used. The conclusion, that the offset is far too small to matter, is robust to this; the figure itself is not an exact measurement of the trained-from mesh.

Two things follow, and the second is the important one.

**Both assets sit ~24-29 deg off the nominal front.** That is not a bug. The concept image shows
the owl posed with a turned head and body, so every reconstruction of it inherits that turn. Both
pipelines inherit it *identically*, which is the sign the canonicalisation works.

**The relative offset is 5.6 deg**, resolvable but far too small to explain the damage. Measured
with surface sampling over 5 seeds, the spread is 0.1 deg, so this is not a precision problem.
Rendering both coarse fits at the same camera confirms it visually: they face the same way.

**Consequence: do not change `--z-rotation-deg` in `scripts/instantmesh_ortho_views.py`,
and do not re-run Stage II expecting a rotation fix to recover the quality.**

### Measurement 2 — DSD is not dragging the geometry toward the baseline's shape

The next hypothesis was that the Wonder3D-derived supervision pulls the InstantMesh geometry
toward the baseline's shape, smearing it. Symmetric Chamfer distance between surface samples
(each mesh centred and divided by its max |coordinate|, so the object spans **2** units, i.e. half-extent normalisation; an earlier version of this README said "unit extent", which is wrong. Passing `--normalisation unit-extent` to `scripts/measure_shape_drift.py` divides by the full extent and gives exactly half the numbers below) says otherwise:

| comparison | distance |
|---|---|
| the two assets at the coarse stage | 0.05984 |
| the two assets after DSD | 0.05811 (**−2.9%**) |
| how far InstantMesh moved during DSD | 0.01918 |
| how far the baseline moved during DSD | 0.01814 (**InstantMesh moved 1.06×**) |

The assets barely converge, and both move about the same amount. Geometric dragging is not the
mechanism.

### Measurement 3 — where the gap actually is

Variance of the Laplacian inside the object mask, on the same validation camera. **This counts
incoherent noise as "detail", so it is not a quality measure** — it only says how much
high-frequency content is present.

| step | InstantMesh | Wonder3D baseline |
|---|---|---|
| 0 | 1204 | 1709 |
| 1000 | 1517 | 2951 |
| 5000 | 1745 (**+45%**) | 3464 (**+103%**) |

The Wonder3D step-5000 value is 3464.3 (previously written 3465). That one render is threshold-sensitive: 3907 / 3464 / 3325 at background thresholds 200 / 245 / 254 (about +-8%), so single-digit differences in this measure are not real. The roughly 2x ratio between the two runs survives any reasonable threshold.

Neither run loses high-frequency content; both gain. But the InstantMesh render starts with
**30% less** of it and ends with **half** as much, never catching up.

The step-0 number is the surprising one. InstantMesh produces a crisp baked 1024x1024 UV texture,
yet its render at step 0 carries *less* high-frequency detail than the Wonder3D fit, which was
built from six 256x256 diffusion images. That points at the render-and-refit round trip:
milestone 4's Option B renders the InstantMesh mesh to six ortho views and refits a NeuS field,
and that refit appears to be discarding the texture quality InstantMesh produced.

### What to do next

1. **Rebuild the supervision for the backend.** *(Done in milestone 6, and the hypothesis is
   refuted.)* Regenerating `outputs/rendered_init_images/owl_1/` and the DreamBooth priors from
   InstantMesh renders at native 1024 px moved the CLIP score by +0.0008 (0.4 SE, CI spanning zero)
   against this milestone's hybrid, so supervision mismatch is not the explanation. Matching view
   resolution (256 px) recovered about a third of the gap and no more. See
   [Milestone 6](#milestone-6--instantmesh-derived-dreambooth-priors-two-resolution-arms). This
   item originally read "the only remaining explanation the measurements above have not ruled out".
2. **Reconsider Option C from the milestone 4 design**, which was deferred to "after milestone 7":
   write the SDF and colour MLP directly from the mesh instead of refitting through renders.
   Measurement 3 gives it a concrete motive it did not have before — if the refit is what loses
   InstantMesh's texture quality, Option B's round trip is the bottleneck and no amount of
   DSD tuning will recover it.

*(Written before milestone 6.)* Step 1 has since been done and did not remove the gap, so the
render-and-refit round trip (item 2) is now the lead explanation for what remains.

---

## Milestone 6 — InstantMesh-derived DreamBooth priors, two resolution arms

> Run dates: **2026-12-01 to 2026-12-02**. Test case `owl_1`, one seed. Artifacts in
> [results/milestone6-instantmesh-priors/](results/milestone6-instantmesh-priors/).

### The pre-registered verdict (stated before any discussion of the figures)

The decision rule was written to [`logs/milestone6/preregistration.txt`](results/milestone6-instantmesh-priors/preregistration_milestone6.txt)
**on 2026-12-01 before any milestone 6 GPU run**, with an addendum and a clarification, also before
any run, fixing how much precision the mean carries (difference >= 0.015 is real, <= 0.005 is "no
measurable difference"). `logs/` is gitignored, so the copy in `results/` is the one that travels
with the repository. Metric: mean CLIP image-image cosine similarity between the concept image and
each of the 180 test renders (RGB panel), `scripts/measure_concept_similarity.py`, model
`openai/clip-vit-base-patch32`, pinned revision `3d74acf9...`, CPU fp32, deterministic.

```
means:  baseline 0.7963   m5-hybrid 0.7527   arm-1024 0.7535   arm-256 0.7689

arm-1024 vs m5-hybrid  +0.0008  SEM 0.0019  95%CI [-0.0029,+0.0045]   +0.4 SE   higher on  89/180
arm-1024 vs baseline   -0.0428  SEM 0.0044  95%CI [-0.0513,-0.0342]   -9.8 SE   higher on  46/180
 arm-256 vs m5-hybrid  +0.0162  SEM 0.0025  95%CI [+0.0112,+0.0212]   +6.4 SE   higher on 121/180
 arm-256 vs baseline   -0.0274  SEM 0.0043  95%CI [-0.0358,-0.0190]   -6.4 SE   higher on  61/180
 arm-256 vs arm-1024   +0.0154  SEM 0.0017  95%CI [+0.0121,+0.0186]   +9.3 SE   higher on 127/180
```

| arm | label by the three-way rule | evidence grade | plain reading |
|---|---|---|---|
| arm-1024 | "partially recovers" (label only, because +0.0008 > 0) | **no measurable difference** from the hybrid | it did nothing |
| arm-256 | **partially recovers** | **real** (+0.0162 >= 0.015) | helped, and did not close the gap |

### What each arm isolates

Both arms keep milestone 5's coarse 3D (one shared checkpoint) and regenerate **every** piece of
supervision from InstantMesh: the six ortho views, `rendered_init_images`, the concept and
reference DreamBooth priors, and the contextual-loss targets. They differ in exactly one thing, the
resolution of the DreamBooth training views.

- **arm-1024** uses InstantMesh's native 1024 px views. Against the milestone-5 hybrid this isolates
  **supervision provenance** (Wonder3D-derived versus InstantMesh-derived).
- **arm-256** uses 256 px views, matching the resolution the baseline's own views had. Against
  arm-1024 it isolates **view resolution** with provenance held fixed.

Stage III verified by bytes, not argument: each arm's six training views are byte-identical to its
own ortho source and byte-different from the other arm's and from the baseline's; the prompt reads
`a 3d model of owl, in the style of sks` (from `obj_name`, no key contamination); the baseline's
`data_rgb/owl_1` was untouched. Stage IV logs confirm each arm loaded its own
`instantmesh{1024,256}_owl_1` priors, not the baseline's.

### What this says

1. **Provenance alone changes nothing.** Regenerating every prior from InstantMesh, at the
   backend's native 1024 px, left the asset statistically identical to milestone 5's hybrid (0.4 SE,
   the CI spans zero, 89/180 is a coin flip). That **refutes the supervision-mismatch hypothesis**,
   the last explanation milestone 5 left standing, on its own terms. This is a null result and is
   reported as one.
2. **Matching view resolution to the baseline helped, and the lower-resolution arm wins**, the
   opposite of the obvious expectation (+0.0154 over arm-1024 at 9.3 SE). The mechanism is a
   **hypothesis, not a finding**: `dreambooth/train_dreambooth.py` does `Resize(512)` +
   `RandomCrop(512)`, so 256 px views are *upscaled* to 512 exactly as the baseline's own 256 px
   views were, whereas 1024 px views are *downscaled*. Nothing here tested that; no run varied the
   resize.
3. **63% of the original gap survives.** arm-256 is still 6.4 SE below the baseline (-0.0274
   against an original baseline-to-hybrid gap of 0.0436). Matched supervision plus matched
   resolution buys back about a third and no more. The remainder still points at the
   **render-and-refit round trip** (milestone 4's rejected "Option C" being the alternative to it),
   which neither arm touched. Milestone 5's measurement 3 showed InstantMesh's step-0 render carrying
   *less* high-frequency detail (1204) than the Wonder3D fit's (1709) despite a crisp baked
   1024x1024 texture. That is consistent with the round trip, not proof of it.

### Contact sheet

[`contact_sheet_four_way_baseline_hybrid_arm1024_arm256.png`](results/milestone6-instantmesh-priors/contact_sheet_four_way_baseline_hybrid_arm1024_arm256.png):
camera indices 0, 30, 60, 90, 120, 150 of `it5000-test`, RGB panel only, one row per asset, each
labelled with its supervision provenance and view resolution. Matched indices are the **same
camera** (verified: all runs use `n_test_views 180`, `input_image_elevation_offset 20`,
`eval_camera_distance 1.5`, `eval_fovy_deg 70.0`), but the assets sit at slightly different
azimuths, so matched indices are not matched views of the owl.

### Timing and memory

Every figure names its run.

| | value | from |
|---|---|---|
| arm-1024 Stage IV, launch to exit | **1 h 56 m 46 s** (7006 s), clean, no interruption | `arm1024_stage4-{start,end}.epoch` (1796179068, 1796186074) |
| arm-256 Stage IV, **net** | **1 h 52 m 28 s** (6748 s) | raw wall clock 11 h 41 m 59 s (1796186113 to 1796228232) **minus a 9 h 49 m 31 s deliberate pause** |
| Stage III, arm-1024 / arm-256 | 15 m 51 s / 16 m 4 s | `arm{1024,256}_stage3-{start,end}.epoch` |
| milestone 5 Stage II (reference) | 1 h 56 m 48 s | milestone 5 |

**The arm-256 pause.** That run was suspended with SIGSTOP at step 700 (2026-12-01 23:53:31) and
resumed 2026-12-02 09:43:02, about ten hours later, at the owner's request. Its progress bar's
`s/it` is permanently poisoned (the elapsed counter spans the pause; it reads about 8 s/it averaged
and about 40 s/it live), so do not quote it. The real rate, measured over a 120 s window after
resume, is **1.20 s/it**. Never quote the raw wall clock. See
[`arm256_PAUSE-NOTE.txt`](results/milestone6-instantmesh-priors/arm256_PAUSE-NOTE.txt).

**VRAM: a floor, not a peak.** Whole-GPU `nvidia-smi` sampler, 10 s interval: arm-1024 **21,979 MiB**
(698 samples, max gap 13 s, 0 poll failures), arm-256 **21,987 MiB** (675 samples). Both are lower
bounds: polling misses short maxima and the figure includes the CUDA context and other processes.
The arm-256 trace has one deliberate 9 h 49 m gap because the sampler was suspended with the run (to
avoid a fake plateau), so `--report` shows coverage 16% and warns about it; that warning is the
pause, not truncation. Samples: `vram_samples_arm1024_stage4.txt`, `vram_samples_arm256_stage4.txt`.

Exports: arm-1024 `model.obj` 16,054,188 B, arm-256 16,073,824 B, each with `.mtl` and texture; 180
test renders per arm; both exit 0 with `max_steps=5000` reached and 0 tracebacks.

### What this milestone does not do

**This is still one asset (`owl_1`) and one seed, and it is not milestone 8.** It does not compare
backends end to end, does not test the `Resize(512)` hypothesis, and did not touch the render-and-refit
step. The CLIP metric measures concept fidelity on this camera set only; absolute scores must not be
quoted as a quality figure. The `measure_azimuth_offset.py` figure cited above carries its own
provenance caveat (second coarse fit, not the trained-from one).

### Environment notes

- Bare `python` here resolves to `/home/aubuntu/.pyenv/versions/3.9.18/bin/python`, **not** this
  project's interpreter. Always run:
  `source /home/aubuntu/miniforge3/etc/profile.d/conda.sh && conda activate themestation && export PATH="$CONDA_PREFIX/bin:$PATH"`
- The CLIP metric needs about 600 MB of weights downloaded to `~/.cache/huggingface` (revision
  pinned in the script; no new package).

### Reproducing the scores

```bash
python scripts/measure_concept_similarity.py --concept data/concept_images/elevation_20/owl_1.png \
  --renders outputs/instantmesh-priors-256/instantmesh256_owl_1/save/it5000-test
```
(and the same with `outputs/instantmesh-priors-1024/instantmesh1024_owl_1/...`, `outputs/demo/owl_1/...`, `outputs/instantmesh/owl_1/...`), then pair by camera index.

---

## Credits

- **ThemeStation:** Zhenwei Wang, Tengfei Wang, Gerhard Hancke, Ziwei Liu, Rynson W.H. Lau. [Project page](https://3dthemestation.github.io/) | [Paper](https://arxiv.org/abs/2403.15383)
- **InstantMesh:** [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh)
- **CRM:** [thu-ml/CRM](https://github.com/thu-ml/CRM)
- **Wonder3D**, **threestudio**, **Diffusers DreamBooth**, **Objaverse rendering:** see the original [README.md](README.md#acknowledgments)
