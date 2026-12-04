> Milestone 1: the unmodified ThemeStation pipeline (Wonder3D baseline) reproduced on an RTX 5090 Laptop (`sm_120`): blockers, pins, code changes, commands, results. Back to the [project README](../../CS535_README.md).

## Original Experiment: Notes and Results

> Reproducing the **unmodified ThemeStation pipeline** (Wonder3D baseline, milestone 1) from a fresh
> clone. Run date **2026-11-29**; `owl_1` (`data/concept_images/elevation_20/owl_1.png`), reference
> `data/reference_models/models/owl.glb`, seed 42. `run.py` line numbers in this file were re-checked
> against commit `ee92ea7`; older notes quoting `:413`, `:511` or `:121` are stale.

### Headline finding

**ThemeStation as published cannot be run today, on any machine, without changes.** The three
pretrained weight repos it depends on were removed from HuggingFace, and the pinned
`torch==1.13.1+cu117` has no kernels for any GPU newer than an RTX 3090/A100.

**Hardware:** RTX 5090 Laptop, 24463 MiB, **`sm_120` (Blackwell)**; driver 595.71.05 (CUDA 13.2);
Ubuntu 24.04.4, kernel 6.17.0-35; miniforge3 26.3.2; Blender not installed. The 24 GB ceiling is
the key fact: the published config assumes a larger card.

**Shipped data:** `data/concept_images/elevation_20/{owl_0,owl_1}.png`,
`elevation_0/{fantastical_diorama_0,fantastical_diorama_1}.png`, `owl.glb`, and reference views
`renderings/elevation_20/owl` (30 images), `renderings/elevation_rand/owl` (60 files). **Only `owl`
runs out of the box**: `fantastical_diorama` has no reference renderings (needs Blender 3.2.2 and a
source `.glb`). `scripts/run.sh` targets `owl_1`; `scripts/run_batch.sh` targets `elevation_0` and
does not work.

### Blocker 1 — the pinned PyTorch silently computes garbage on this GPU

On `sm_120`, `torch==1.13.1+cu117` reports `arch_list ['sm_37',...,'sm_86']` (no `sm_120`) and a
1000×1000 random matmul sums to exactly `MATMUL OK 0.0`. PyTorch warns but **does not raise**:
`torch.randn(..., device='cuda')` returns zeros and every kernel is a no-op, so the pipeline
appears to run and emits nothing (CUDA init also hung ~6 min). On any 50-series card check
`torch.cuda.get_arch_list()` first. Fixed with **torch 2.7.1+cu128** (2.7.0 is the first with
`sm_120` wheels); the matmul returns `16493.4`.

### Blocker 2 — the pretrained models no longer exist on HuggingFace

`stabilityai/stable-diffusion-2-1-base`, `stabilityai/stable-diffusion-2-1` and
`lambdalabs/sd-image-variations-diffusers` return 404 (`RepositoryNotFoundError`) **even for a
logged-in user**: not gating (the same token reads `FLUX.1-dev`, `Llama-3.2-1B`; `sd-vae-ft-mse`
still resolves). Every stage depends on them. Substitutes, audited against the originals:

| original | substitute | check |
|---|---|---|
| `stabilityai/stable-diffusion-2-1-base` | `sd2-community/stable-diffusion-2-1-base` | unet `sample_size=64`, `cross_attention_dim=1024`, `attention_head_dim=[5,10,20,20]`; text encoder 1024-dim/23 layers/vocab 49408; PNDM **`prediction_type=epsilon`** |
| `stabilityai/stable-diffusion-2-1` | `nlightcho/stable-diffusion-2-1` | unet `sample_size=96` (768 px), DDIM **`prediction_type=v_prediction`** |
| `lambdalabs/sd-image-variations-diffusers` | `flamehaze1115/wonder3d-v1.0` | same repo as the Wonder3D UNet; complete `MVDiffusionImagePipeline` (`_diffusers_version 0.19.3`) with the `vae/`, `image_encoder/` (`projection_dim=768`), `feature_extractor/`, `scheduler/` Wonder3D took from lambdalabs |

**`sample_size` is the discriminator**: many "stable-diffusion-2-1" repos are the 768 model and not
drop-ins for `-base` (17 of 141 hits had the 512/1024 shape). The mirrors cannot be verified
byte-identical, so this is a *reproduction with substituted weights*, not a bit-exact rerun.

**Wonder3D checkpoint.** The OneDrive link cannot be scripted; download the **whole**
`flamehaze1115/wonder3d-v1.0` into `Wonder3D/ckpts/` (2.5 GB) and set, in
`Wonder3D/configs/mvdiffusion-joint-ortho-6views.yaml`, `pretrained_model_name_or_path: './ckpts/'`
(was lambdalabs) and `pretrained_unet_path: './ckpts/'`. Only `unet/` is read from `ckpts`
(`test_mvdiffusion_seq.py:254`), whatever the README's listing implies.

### Blocker 3 — environment traps that have nothing to do with ThemeStation

None produces an obvious error.

1. **`pip` installs into the wrong Python.** `conda create -n themestation python==3.10` yields an
   env with no `pip`; `pip` on `PATH` was pyenv's 3.9 (2.3 GB of `cp39` torch into the wrong
   interpreter). `conda install -y pip` first; always `python -m pip`.
2. **`python==3.10` means exactly 3.10.0**, whose `Python.h:44` includes `<crypt.h>`, absent on
   Ubuntu 24.04: source builds (e.g. `pysdf`) die with `fatal error: crypt.h`. Fix
   `conda install -y -c conda-forge libxcrypt`, or pin `python=3.10` (single `=`).
3. **nerfacc / tiny-cuda-nn JIT needs the in-env `nvcc` first on `PATH` AND the CUDA include path;
   both, or it fails.**
   - `/usr/bin/nvcc` (Ubuntu's `nvidia-cuda-toolkit`, **CUDA 12.0**) shadows the 13.x under
     `/usr/local`, and 12.0 cannot target `sm_120`. Install `cuda-toolkit=12.8` *in the conda env*
     and put its `bin` first (`export PATH="$CONDA_PREFIX/bin:$PATH"`).
   - **nerfacc cannot JIT-compile without the CUDA include path** *(found 2026-12-02, first fresh
     coarse-3D fit on a new asset)*. Symptom: `ImportError: cannot import name 'csrc' from
     'nerfacc'`, then a ninja failure. The `nvcc` steps compile fine for `sm_120`; the **host C++
     compile** fails with `c10/cuda/CUDAStream.h:3:10: fatal error: cuda_runtime_api.h: No such
     file or directory`. The header is in `$CONDA_PREFIX/targets/x86_64-linux/include/`, not
     `$CONDA_PREFIX/include/` where torch looks. **`CUDA_HOME` alone is NOT sufficient (tested,
     still fails).** Both needed:
     ```bash
     export CUDA_HOME="$CONDA_PREFIX"
     export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
     ```
     It looks like an nvcc problem but is a host-compiler one. It was latent for days:
     `nerfacc_cuda.so` is dated Nov 30, so later work used a cached build and never exercised the
     compile path. It blocks **any fresh coarse-3D fit on a clean checkout**.
4. **`setuptools>=81` removed `pkg_resources`**, imported by `pytorch-lightning==2.0.0` and
   tiny-cuda-nn's `setup.py`. Pin `setuptools<81`.
5. **`pip install -r requirements.txt` cannot work as one command**: `git+.../nvdiffrast` fails at
   metadata (`run 'pip install' with --no-build-isolation`) and, as pip resolves the whole file
   first, that aborts **every** package. Install the `git+` entries separately, after torch, with
   `--no-build-isolation`.
6. **Six shell scripts end with a bare `\` and no trailing newline** (`tail -c 1` = `5c`):
   `scripts/run_{coarse3d_video,optimization,optimization_resume,render_init_images}.sh` and
   `dreambooth/scripts/run_train_{init,reference}.sh`. Bash passes a literal `\` argument and
   threestudio dies with `TypeError: ExperimentConfig.__init__() got an unexpected keyword
   argument '\'` (it hits `run_optimization.sh`, the main Stage II script). Append a newline.
7. **`run.py` requires `CUDA_VISIBLE_DEVICES`.** [run.py:656](../../run.py#L656) calls
   `os.environ.get("CUDA_VISIBLE_DEVICES").split(",")` unguarded: unset gives `AttributeError:
   'NoneType' object has no attribute 'split'` in 0.02 s, and `scripts/run.sh` does not set it.
   **`--gpu_ids` is an *index into* that variable, not a GPU id** (`run.py:657`).
   `generate_concept.py` has the same line. `export CUDA_VISIBLE_DEVICES=0` first.
8. **`run.py` silently overrides `--input_image_elevation_offset` from the directory name**
   (`run.py:659-660`) when `--test_img_dir`'s last `_` token is numeric: `elevation_0` with an
   explicit `20` gets 0.
9. **`run.py` reports success when a stage fails.** `run_bash()` ([run.py:24-44](../../run.py#L24-L44))
   never checks the return code, so `Multi-view images of owl_1 generated!` follows a traceback.
   **Read `logs/<obj>.txt`; check for the artifact.** Run one `--flag` per invocation to see which
   stage failed.
10. **`run.py:347` opens `{log_root}/{prior_key}.txt` with mode `"w"`** (default `logs/<obj>.txt`),
    so a later invocation for the same object destroys the earlier log; it already destroyed the
    baseline's Stage IV training log (provenance note below). Pass a fresh `--log_root` per
    invocation, export-only reruns included.
11. **`--run_batch` injects `--remove_dreambooth_ckpt`** into every child (`run.py:562`), deleting
    the DreamBooth checkpoints after inference (`run.py:471-476`).

### Dependency pins that had to change

| `requirements.txt` | used instead | reason |
|---|---|---|
| `torch==1.13.1+cu117` | `torch==2.7.1+cu128` | no `sm_120` kernels |
| `torchvision==0.14.1` | `torchvision==0.22.1+cu128` | match torch |
| `triton==2.1.0` | `triton==3.3.1` | torch 2.7.1 needs it; the old pin drags torch back |
| `xformers==0.0.16` | **removed** | below |
| `numpy` (→ 2.x) | `numpy<2` → 1.26.4 | `np.Inf` gone in 2.0; `pytorch_lightning==2.0.0` uses it (`model_checkpoint.py:445`) |
| `opencv-python` (→ 5.1) | `opencv-python<4.10`, `opencv-python-headless<4.10` | OpenCV 5 needs `numpy>=2` |
| `libigl` (→ 2.6.3) | `libigl==2.5.1` | 2.6 dropped `fast_winding_number_for_meshes`, `point_mesh_squared_distance`, `read_obj` (`threestudio/utils/ops.py:7`) |
| `huggingface_hub` | `huggingface_hub==0.25.2` | `diffusers==0.19.3` imports `cached_download`, removed in 0.26 |
| (unpinned) | `setuptools<81` | restores `pkg_resources` |

All else kept its pin (`pytorch-lightning==2.0.0`, `diffusers==0.19.3`, `transformers==4.28.1`,
`accelerate==0.24.1`, `nerfacc==0.5.2`, `torchmetrics==1.2.0`).

#### xformers is unusable on Blackwell

`xformers==0.0.16` is welded to torch 1.13.1; the torch-2.7.1 build (`0.0.31`) installs but
**hard-aborts the process** on the first attention call, every shape and dtype:
`CUDA error (.../flash-attention/hopper/flash_fwd_launch_template.h:188): invalid argument` (it
dispatches the Hopper `sm_90` FlashAttention kernel; a CUDA abort, not catchable). Two steps, both
required: `python -m pip uninstall -y xformers`, and
`enable_xformers_memory_efficient_attention: false` in the Wonder3D yaml, because
`Wonder3D/test_mvdiffusion_seq.py:270` **raises** if the flag is true and xformers is missing. No
cost: torch 2.7 uses native SDPA (`AttnProcessor2_0`).

### Code changes that were genuinely required

| file | change | why |
|---|---|---|
| `Wonder3D/mvdiffusion/models/transformer_mv2d.py` | `MVAttnProcessor` accepts `cross_domain_attention`, uses SDPA | **upstream bug**: the block always passes it, only `XFormersMVAttnProcessor` accepted it, so the non-xformers path never worked |
| `threestudio/utils/misc.py`, `launch.py`, `systems/themestation.py`, `models/prompt_processors/base.py` | `torch.load(..., weights_only=False)` | torch ≥2.6 defaults to `True`, rejecting the omegaconf `ListConfig` in our own checkpoints |
| `launch.py` | scoped `torch.load` shim around `--export` | the one path where **Lightning** loads the checkpoint, so call-site fixes never apply; `add_safe_globals` needs 19 entries incl. `getattr`, forfeiting what `weights_only` provides |
| `threestudio/models/guidance/stable_diffusion_vsd_guidance.py` | load the DreamBooth unet with `torch_dtype=self.weights_dtype` | **latent bug**: `from_pretrained(..., unet=unet, torch_dtype=...)` does not cast a caller-supplied module, so the unet stayed fp32 → `mat1 and mat2 must have the same dtype, but got Half and Float` (hidden only by `half_precision_weights: false`) |
| same file | `LoRAAttnProcessor2_0` when SDPA exists | legacy one materialises `[b*heads, q, k]`; same signature and `state_dict` keys |
| `threestudio/models/geometry/base.py` | gradient-checkpoint the isosurface evaluation | memory hog, below; **identical output** |
| `loss/contextual.py` | cap VGG feature maps to 64×64 | **approximation, not equivalence**, below |
| 6 shell scripts | append trailing newline | Blocker 3.6 |
| `dreambooth/scripts/run_train_{init,concept,reference}.sh` | `--gradient_checkpointing` | OOM; results unchanged |
| `configs/*.yaml`, `dreambooth/**`, Wonder3D config | repo-id substitutions | models gone |
| `dreambooth/scripts/run_generate_concept_{single,group}.sh` | delete trailing `done;`; add `--gradient_checkpointing` | **upstream bug**: a terminator with no `for`/`while`, rejected at bash *parse* time, so Stage I generation never ran as shipped; plus the same 24 GB OOM |
| `dreambooth/text2img.py` | `torch_dtype=torch.float16` on pipeline *and* unet/text encoder; chunk sampling | **upstream bug**: `dtype=` is not a `from_pretrained` parameter, so it was silently ignored and generation ran in **fp32**; caller-supplied modules are never cast; OOM at 24 GB |
| `dreambooth/generate_concept.py` | `;` → `&&` before cleanup | **upstream bug**: checkpoints were deleted even when generation failed, destroying 12 min of training |

### Fitting Stage II into 24 GB

Five OOMs. After construction and `.to(gpu)`, **only 7.7 GB is weights** (four SD 2.1 UNets
dominate; LoRA 10 MB each, geometry 221 MB, contextual VGG 80 MB); ~15.7 GB was activations.

1. **fp32 guidance → fp16** (`half_precision_weights: true`, threestudio's own default at
   `stable_diffusion_vsd_guidance.py:53`, which ThemeStation overrode): ~7 GB. Needs the unet dtype fix.
2. **`LoRAAttnProcessor2_0`**: ~850 MB.
3. **ContextualLoss cap.** `loss/contextual.py` builds an `(N, H*W, H*W)` matrix; VGG19 `relu3_4` at
   512×512 is 128×128, so each intermediate is `16384² × 4 B = 1.07 GB`, several kept for backward
   (~8–10 GB). Capped to 64×64 one forward+backward is **0.99 GB**. **This slightly changes the
   loss** (the only fix that perturbs the published maths); `THEMESTATION_CX_MAX_FEATURE_SIZE=0`
   restores it.
4. **Isosurface evaluation.** `BaseImplicitGeometry._isosurface` evaluates the whole
   `isosurface_resolution: 192` grid (**7,077,888 points**) in one call, keeping every MLP
   activation (`isosurface_chunk` defaults to `0` and `chunk_batch` with `chunk_size <= 0` just calls
   the function, so chunking never happens). Checkpointing it is **mathematically identical** and
   keeps resolution 192 and 512×512 renders; `THEMESTATION_ISOSURFACE_CHECKPOINT=0` disables.

Result: Stage II at **21.5 GB of 24 GB** *(console-recorded 2026-11-29, not re-verifiable, see the
provenance note; milestone 5's InstantMesh-initialised run measured 22,013 MiB of 24,463, a
whole-GPU `nvidia-smi` lower bound, corroborating the magnitude)*. Batch size, resolution, learning
rates, steps, loss weights and seed are the published config's.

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

### Results

Wall clock, `owl_1`, seed 42.

| stage | produces | time |
|---|---|---|
| I — Wonder3D multi-view | 6 RGB + 6 normal views, 256×256 | **67 s** |
| II — coarse 3D (instant-nsr-pl, 5000 steps) | SDF ckpt + marching-cubes mesh | **~6 min** |
| III — DreamBooth ×3 + img2img | concept prior, reference prior, 20 pseudo-views | **15 min 41 s** |
| IV — DSD optimization (5000 steps) | final theme-aware 3D asset | **1 h 53 min 42 s** (1.36 s/it), console-recorded |
| mesh export (`scripts/export_mesh.sh`) | textured OBJ + MTL + baked texture | **1 min 28 s** |

Total **~2 h 17 min** (67 s + 6 min + 15 min 41 s + 113 min 42 s). Stage IV dominates by an order of
magnitude and is *unchanged* by the backend swap, which only touches the first ~7 min: it can change
the *quality* Stage IV starts from, not the total time.

- **Stage I:** `Wonder3D/outputs/cropsize-192-cfg3.0/owl_1/`, 6 view-consistent views.
- **Stage II:** `Wonder3D/instant-nsr-pl/exp/mesh-ortho-owl_1/ckpts/epoch=0-step=5000.ckpt` (98 MB);
  `it5000-mc192.obj` **109,664 v / 219,324 f, watertight**, bounds
  `[[-0.489,-0.420,-0.734],[0.495,0.495,0.740]]`.
- **Stage III:** `dreambooth/ckpt/base_model/owl_1_text/checkpoint-{150,300}`,
  `dreambooth/ckpt/reference_model_elevation_rand/owl_1/checkpoint-150`,
  `dreambooth/data/img2img_20views/owl_1_text/checkpoint-150_strength50/`. Peak **~23.7 GB of 24 GB
  even with gradient checkpointing**: no headroom.
- **Stage IV:** 5000 steps at a flat **1.36 s/it**, **21.5 GB of 24 GB**, GPU 100%; training
  **1:52:59**, whole invocation (loading + 180-view test render) **113 min 42 s**. The step-100
  validation render (under 3 min in) is the cheapest health check: a diverging run already looks
  wrong there. Outputs in `outputs/demo/owl_1/`: `ckpts/epoch=0-step=5000.ckpt` (248 MB; `last.ckpt`
  identical), `save/it<N>-<v>.png` (validation every 100 steps), `save/it5000-test/{0..179}.png`
  (turntable), `configs/parsed.yaml`.

> **Provenance of the Stage IV figures.** Only the step count is verifiable (the checkpoint carries
> `global_step` 5000). The 1.36 s/it, 21.5 GB and timings were **recorded from the console and
> cannot be re-verified**: `logs/owl_1.txt` (47,560 B) holds only the later `--export_mesh` run
> (180-view `Predicting DataLoader`, `Export assets saved to outputs/demo/owl_1/save`) because
> `run.py:347` opens it with mode `"w"` (Blocker 3.10). Milestone 5's instrumented run trained
> 1:53:55 at 1.367 s/it vs 1:52:59, a 56 s (0.8%) difference over 5000 steps, so the figure is almost
> certainly right, just not re-derivable. No log ever contained a `5000/5000` string.

The result matches the paper's Figure-1-style results: reference silhouette and pose, concept
detail (feather markings, blue tunic with yellow belt, distinct iris/pupil), smooth normals with
belt and cape edges as real geometry.

#### Exporting a mesh

`sh scripts/export_mesh.sh` (1 min 28 s) writes `outputs/demo/owl_1/save/it5000-export/{model.obj,
model.mtl, texture_kd.jpg}`: `model.obj` 14 MB, **70,684 v / 141,364 f**, 107,411 UVs; texture
1024×1024, 520 KB (noise-looking UV-island padding around correct charts). The exporter remeshes
(Stage II's mesh is 109,664 v / 219,324 f). It needs Blocker 3.7 and the `launch.py` `torch.load` shim.

#### Where the output goes, and disk

One asset spans **five roots**, and images and video of the *same render* land in different ones:
`Wonder3D/outputs/` (Stage I views); `Wonder3D/instant-nsr-pl/exp/` (Stage II ckpt, mesh, turntable);
`dreambooth/ckpt/`, `dreambooth/data/` (Stage III); `outputs/<task>/<obj>/` (Stage IV ckpt, configs,
**stills**); `outputs_video/<task>/<obj>/` (Stage IV **videos**, e.g.
`outputs_video/demo/owl_1/save/it5000-test.mp4`), because `ThemeStation.__init__` hard-codes
`self.video_dir = "outputs_video"` ([themestation.py:41](../../threestudio/systems/themestation.py#L41)).
All match `outputs*` at `.gitignore:200`. `scripts/show_result.sh` prints an inventory (`-l`
inventory only, `-b` also builds `review/convergence.mp4` + `final_views.png`, `-n owl_0` another
object).

**Disk: ~15 GB per asset**, almost all Stage III (each prior is a full SD-2.1 copy, 3.2 GB unet +
1.3 GB text encoder per checkpoint; `dreambooth/ckpt/` alone is 14 GB). `--remove_dreambooth_ckpt`
deletes them after Stage IV. Leave it **off** while iterating (a Stage IV retry then costs 1 h 53 min
instead of 2 h 09 min), on for the final run.

#### A failure mode worth remembering

A Stage III OOM does not announce itself: the first DreamBooth dies at step 1 of 150, writes no
`checkpoint-150`, and the next three steps fail misleadingly:

```
HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name':
    './ckpt/base_model/owl_1_text/checkpoint-150/unet'
ValueError: Instance data/img2img_20views/owl_1_text/checkpoint-150_strength50 images root doesn't exists.
FileNotFoundError: './data/img2img_20views/owl_1_text/checkpoint-150_strength50'
```

If you see those three, scroll *up* for the OOM in the first DreamBooth.

### ⚠️ The pipeline writes generated data into the tracked `data/` tree

`dreambooth/train_dreambooth.py` (~line 764) copies the reference renderings next to the originals,
creating `data/reference_models/renderings/elevation_rand/owl_1/` (75 files, 16 MB). Trap: **`owl` is
real input, `owl_<id>` is generated**, side by side. **Fixed:** `.gitignore` carries
`data/reference_models/renderings/*/*_[0-9]*/` (matches `owl_1`/`owl_0`, not `owl`). The `outputs*`
rule has no leading slash, so it also catches `outputs_video/` and `dreambooth/outputs/`. Since
these rules hide all results, curated results go in `results/` (tracked; see
[results/README.md](../../results/README.md)).

`.gitignore` also carries `*.sh`. **A rule has no effect on a path git already tracks**: the 25
upstream `.sh` files stay tracked (the 9 with fixes show as modified), but *new* `.sh` files are
silently ignored. Commit one with `git add -f path/to/script.sh`.

### Experiments beyond the baseline

Milestone 1 covered **Stage II only** (the paper's 3D modelling; `run.py`'s stages I–IV are its
sub-steps). The paper's **Stage I** (concept image generation) is upstream; the repo ships
`owl_0/1.png` already made, which is why it is easy to miss.

| experiment | status |
|---|---|
| Stage II 3D modelling, one concept image; mesh export | **done**, `owl_1` |
| Stage I concept generation | **done**, 320 images in 29 min 42 s |
| Stage I *controllable* generation (`generate_concept_control.sh`); batch (`scripts/run_batch.sh`); new reference model (needs **Blender 3.2.2**); `owl_0` (~2 h 17 min) | not yet run |

**Stage I.** Fixes are in the code-changes table (`done;`, `--gradient_checkpointing`, `text2img.py`
fp16, `;` → `&&`). Two more details: `num_images_per_prompt=20` plus classifier-free guidance is **40
latents at 512×512 per UNet call**, now chunked by 5 (`THEMESTATION_T2I_CHUNK`; image count
unchanged, samples random either way); and `--checkpointing_steps=25` with
`--strat_checkpointing_step=75` (sic, upstream's typo) saves **8 checkpoints of ~4.6 GB, ~37 GB**,
before cleanup, so check free disk.

```bash
cd dreambooth
CUDA_VISIBLE_DEVICES=0 python generate_concept.py --obj_name owl --obj_type single \
    --base_dir ../data/reference_models/renderings/elevation_20 --gpu_ids 0 --port 20000
```

gives **320 images in 29 min 42 s** (DreamBooth 6 min 22 s, 250 steps at 1.27 s/it; ~23 min
sampling: 8 checkpoints × 40 images, 100 steps) in
`dreambooth/output/concept_image_single_elevation_20/owl/checkpoint-<N>/` (79 MB);
`ckpt/reference_model_elevation_20/` is deleted automatically on success. Sample:
[results/stage1-concept-generation/owl/](../../results/stage1-concept-generation/owl/). **The checkpoint
choice matters, because Wonder3D needs a whole object, not a crop:** **75** is most diverse and
consistently **full-body** (prefer early ones); 150 has strong style but drifts to **close-up
crops** (unusable downstream); 250 is tightest but converges on one outfit. Concept images still
need their **background removed manually** (Clipdrop/Photoshop); the shipped owls already have it.

### What this means for the InstantMesh/CRM swap

- Stage II is at 21.5 GB of 24 GB (baseline; 22,013 MiB InstantMesh-initialised) and Stage III at
  ~23.7 GB: **any new backend must fit in what is left**, which is very little.
- The `MVAttnProcessor` fix is Wonder3D-only; `loss/contextual.py`, `geometry/base.py` and the VSD
  guidance fixes are in the *shared* Stage II path and stay needed.
- Reproduction depends on third-party mirrors; archive the weights somewhere the team controls.

---

