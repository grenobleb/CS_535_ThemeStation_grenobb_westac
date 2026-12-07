# ThemeStation — CS535 Project Fork

> **This repository is a fork of [ThemeStation](https://github.com/3DThemeStation/ThemeStation), made for CS535 Computer Graphics at SUNY Polytechnic Institute.**
> The original work, code and paper belong to the ThemeStation authors (Wang et al., SIGGRAPH 2024). See the original [README.md](README.md) for how to cite them. This file is self-contained: it holds the results, a brief list of our modifications, and everything needed to set up and re-run the experiments.

**Group members:** Aiden West, Brendan Grenoble

**Course:** CS535 Computer Graphics, SUNY Polytechnic Institute | **Professor:** Dr. Reale

**Contents:** [What this is](#what-this-is) | [Results at a glance](#results-at-a-glance) | [Modifications](#modifications-to-the-original-repo) | [Data](#data) | [Environment setup](#environment-setup) | [Running the experiments](#running-the-experiments) | [Where things are](#where-things-are) | [Progress tracker](#progress-tracker) | [Known issues](#notes--known-issues) | [Credits](#credits)

---

## What this is

ThemeStation builds a 3D asset in the theme of a concept image. Its authors left one item unfinished: *update our code to support more powerful image-to-3D models, such as InstantMesh/CRM, to obtain the initial 3D*. We finished it. [InstantMesh](https://github.com/TencentARC/InstantMesh) can now replace Wonder3D as the producer of the initial (coarse) 3D model in Stage II, selected by one flag. We then tested three questions on two owl assets: does the new backend give better final assets, does it matter whether the DreamBooth priors also come from InstantMesh, and is it faster end to end. The answers are in the next section. Hardware used throughout: RTX 5090 Laptop, 24 GB, `sm_120` (Blackwell), Ubuntu 24.04.

---

## Results at a glance

Concept-image CLIP similarity, mean over 180 test renders (higher is closer to the concept image):

| asset | supervision | CLIP similarity |
|---|---|---|
| owl_0 Wonder3D baseline (full pipeline) | Wonder3D | 0.8262 |
| owl_0 InstantMesh end to end (256 px) | InstantMesh | 0.8185 |
| owl_1 Wonder3D baseline | Wonder3D | 0.7963 |
| owl_1 milestone-5 hybrid | InstantMesh coarse + Wonder3D priors | 0.7527 |
| owl_1 arm-1024 | InstantMesh, 1024 px views | 0.7535 |
| owl_1 arm-256 | InstantMesh, 256 px views | 0.7689 |

1. **The quality deficit is asset-dependent, not a property of the backend.** On `owl_0` InstantMesh trails by only -0.0077 (-2.8 SE, and it scores *higher* on 94/180 views: weak evidence either way). On `owl_1` it trails by -0.0274 (6.4 SE, clearly visible). The conclusion drawn from `owl_1` alone does not generalise.
2. **Supervision provenance changed nothing; view resolution did, backwards from expectation.** Regenerating every prior from InstantMesh at its native 1024 px moved the score by +0.0008 (0.4 SE, CI spanning zero). At 256 px it moved +0.0162 (6.4 SE) — the *lower*-resolution arm winning. Untested hypothesis: `train_dreambooth.py` does `Resize(512)` + `RandomCrop(512)`, so 256 px views are upscaled exactly as the baseline's were, while 1024 px views are downscaled.
3. **63% of `owl_1`'s gap survives.** Arm-256 is still -0.0274 against an original gap of 0.0436. The remainder most likely traces to the render-and-refit round trip rather than to supervision — consistent with the data, not proven.
4. **There is no end-to-end runtime advantage.** Full pipeline on `owl_0`: Wonder3D 2 h 18 m 47 s, InstantMesh 2 h 19 m 14 s, 27 s apart. The backends differ only in view generation (67 s diffusion vs about 35 s mesh plus ortho render); NeuS fit, DreamBooth and DSD are identical code.

**Limits on all of the above.** The metric measures concept fidelity over a fixed camera set, not 3D quality in the abstract, and scores are comparable **only within one asset** — `owl_0`'s 0.82 and `owl_1`'s 0.79 are different concept images. The two assets were also not produced the same way: `owl_0` had a fresh end-to-end run with the best-known configuration, while `owl_1`'s best arm reused a 30 November coarse fit with priors retrofitted, so some of `owl_0`'s advantage may come from the pipeline being run properly rather than from the asset. Within `owl_0` the comparison *is* matched (same concept, cameras, seed, step count; only the backend differs), which is what makes -0.0077 meaningful. **n = 2 assets, one seed each.** Full numbers: `owl_1` in [Milestone 6](docs/milestones/06-instantmesh-priors.md), `owl_0` in [Milestones 7-8](docs/milestones/07-08-full-pipeline-and-comparison.md).

### Figures

![owl_0 baseline above, InstantMesh below, six matched cameras](results/milestone8-comparison/owl0_baseline_vs_instantmesh.png)

**What to notice.** Surface detail, not silhouette: feathers, hood trim and belt buckle are at comparable fidelity in both rows, and the back (cameras 90 and 120), where single-image methods usually fail, is as plausible in the InstantMesh row as in the baseline's. What differs is proportion — the InstantMesh owl is slimmer, taller, longer-legged — which CLIP only partly registers. That is why the gap here is small yet not zero.

![owl_1 four way: baseline, hybrid, arm-1024, arm-256](results/milestone8-comparison/owl1_four_way.png)

**What to notice.** The hybrid row (second) is the damaged one: its face has collapsed into a smear and its tunic is blurred. Both InstantMesh-prior rows repair that visibly, yet are nearly indistinguishable from each other — the +0.0154 CLIP gap between them is subtle on screen. The baseline (top) keeps the crisper face: white brow and ringed yellow eyes where the InstantMesh rows show a dark mask, plus more varied plumage on the backs. This is the asset where the deficit is real, and it is why finding 1 needs the second owl: from `owl_1` alone you would conclude the backend is simply worse.

![camera 0 of all four finals](results/milestone8-comparison/both_assets_summary.png)

**What to notice.** The outcome of the whole project is in the contrast between the two rows: the same backend lands near parity on `owl_0` (top, differing mainly in proportion) and clearly behind on `owl_1` (bottom, duller plumage and a less defined face). Two data points, not a law — and the rows were not produced the same way.

---

## Modifications to the original repo

Brief version; the evidence for each row is in the linked milestone write-up under [docs/milestones/](docs/milestones/).

| what changed | where | why |
|---|---|---|
| New flag `--coarse_3d_backend {wonder3d,instantmesh}` (default `wonder3d`, so the original behaviour is untouched). Checkpoints go to a separate experiment directory so the baseline is never overwritten; every consumer goes through one `coarse3d_ckpt_path()` helper | [run.py](run.py) | the actual project goal; [M4](docs/milestones/04-coarse3d-backend.md) |
| New flags `--prior_key` and `--views_root`, and the stage commands rebuilt as `pipeline_commands()` / `build_arg_parser()` so they can be unit-tested | [run.py](run.py) | two prior sets (1024 px and 256 px views) must coexist for one asset without overwriting each other; [M6](docs/milestones/06-instantmesh-priors.md) |
| InstantMesh orthographic-view renderer: renders the textured mesh to the six ortho views the unchanged instant-nsr-pl fit expects (Option B: keeps the texture, leaves Stage II alone) | [scripts/instantmesh_ortho_views.py](scripts/instantmesh_ortho_views.py), [scripts/run_coarse3d_instantmesh.sh](scripts/run_coarse3d_instantmesh.sh) | InstantMesh outputs a mesh, Stage II consumes a checkpoint; [M4](docs/milestones/04-coarse3d-backend.md) |
| Measurement tools: CLIP concept similarity, shape drift, render detail, azimuth offset, GPU-memory sampling and VRAM wrappers | `scripts/measure_*.py`, [scripts/sample_gpu_memory.py](scripts/sample_gpu_memory.py), [scripts/instantmesh_vram_wrap.py](scripts/instantmesh_vram_wrap.py), [scripts/launch_vram_wrap.py](scripts/launch_vram_wrap.py) | the comparison needs a pre-registered metric and honest memory numbers; [M6](docs/milestones/06-instantmesh-priors.md), [azimuth](docs/milestones/azimuth-investigation.md) |
| Checksum manifest over the irreplaceable baseline data | [scripts/protected_paths_manifest.py](scripts/protected_paths_manifest.py) | `run.py` opens its log with mode `"w"` and already destroyed one training log ([run.py:347](run.py#L347)); overwrites are now detectable |
| Test suite: **132 tests, none upstream** (run `pytest tests`) | [tests/](tests/) | guards the command builder, the ortho renderer, the metric, the manifest, and the `strict=False` checkpoint-loading hole that would let Stage II silently ignore the new checkpoint |
| Fixes to get the *original* pipeline running at all: `MVAttnProcessor` upstream bug, `torch.load(weights_only=False)` for torch >= 2.6, unet dtype and LoRA SDPA fixes, fp16 and gradient-checkpointed memory reductions, ContextualLoss 64x64 cap, six shell scripts missing a trailing newline, Stage I `done;` and `;` to `&&` bugs, repo-id substitutions for removed weights | `Wonder3D/`, `threestudio/`, `dreambooth/`, `configs/`, `scripts/*.sh` | the published pipeline does not run on `sm_120` / 24 GB; full table in [M1](docs/milestones/01-baseline-original-experiment.md#code-changes-that-were-genuinely-required) |

Milestone write-ups: [1 baseline](docs/milestones/01-baseline-original-experiment.md), [3 InstantMesh standalone](docs/milestones/03-instantmesh-standalone.md), [4 coarse-3D backend](docs/milestones/04-coarse3d-backend.md), [5 Stage II from InstantMesh](docs/milestones/05-stage2-from-instantmesh.md), [azimuth investigation](docs/milestones/azimuth-investigation.md), [6 InstantMesh priors](docs/milestones/06-instantmesh-priors.md), [7-8 full pipeline and comparison](docs/milestones/07-08-full-pipeline-and-comparison.md).

---

## Data

**No new dataset was introduced.** The evaluated assets are ThemeStation's own sample data, in-tree and nothing to download:

- concept images: `data/concept_images/elevation_20/owl_{0,1}.png` (and `data/concept_images/elevation_0/fantastical_diorama_{0,1}.png`)
- reference model: `data/reference_models/models/owl.glb`

All of these arrive in upstream's own initial commit (`3f61b46 "upload code"`), not in anything we added.

**What does have to be acquired is model weights.** The original Hugging Face repos for the three pretrained models 404 even when logged in, so this is a **reproduction with substituted weights, not a byte-identical one**. The audited substitutes are:

| role | substitute |
|---|---|
| Stable Diffusion 2.1 base | `sd2-community/stable-diffusion-2-1-base` |
| Stable Diffusion 2.1 | `nlightcho/stable-diffusion-2-1` |
| Wonder3D | `flamehaze1115/wonder3d-v1.0` |

How to obtain each one, plus the CLIP metric's weights and InstantMesh's four network dependencies: [Weights and third-party mirrors](#4-weights-and-third-party-mirrors).

Separately, we re-ran ThemeStation's **Stage I to generate** concept images as an experiment (320 images in 29 min 42 s; checkpoint 75 chosen). That is in [results/stage1-concept-generation/](results/stage1-concept-generation/) and is an experiment, not the dataset under test.

---

## Environment setup

Every requirement and blocker below was hit for real, in the order you will hit them. Each item ends with a link to the milestone section holding the full evidence.

### 0. Which Python are you running

Bare `python` on this machine is `/home/aubuntu/.pyenv/versions/3.9.18/bin/python`, **not** this project's interpreter. Never trust it. Activate the env every time, with the env `bin` first on `PATH`:

```bash
source /home/aubuntu/miniforge3/etc/profile.d/conda.sh && conda activate themestation && export PATH="$CONDA_PREFIX/bin:$PATH"
```

`$CONDA_PREFIX/bin` must be **first** on `PATH`: nerfacc JIT-compiles CUDA against the first `nvcc` it finds, and `/usr/bin/nvcc` (Ubuntu's CUDA 12.0) rejects `sm_120`. `pip` has the same trap — a fresh conda env may have none, and the `pip` on `PATH` was pyenv's 3.9 (2.3 GB of `cp39` torch into the wrong interpreter). `conda install -y pip` first, and always `python -m pip`.
([Milestone 1, Blocker 3 items 1 and 3](docs/milestones/01-baseline-original-experiment.md#blocker-3--environment-traps-that-have-nothing-to-do-with-themestation); [Milestone 6, Environment notes](docs/milestones/06-instantmesh-priors.md#environment-notes))

### 1. The PyTorch that silently returns zeros

On `sm_120`, the pinned `torch==1.13.1+cu117` (ThemeStation) and InstantMesh's pinned `torch 2.1.0+cu121` have **no `sm_120` kernels**. PyTorch warns but does not raise: `torch.randn(..., device='cuda')` returns **zeros**, every kernel is a no-op, and the pipeline appears to run and emits nothing. Use **torch 2.7.1+cu128** (2.7.0 is the first with `sm_120` wheels) and check before anything else:

```bash
python -c "import torch;al=torch.cuda.get_arch_list();s=torch.randn(1000,1000,device='cuda').sum().item();assert 'sm_120' in al and abs(s)>1.0,(al,s);print('OK',s)"
```

A good torch reports `sm_120` in the arch list and a non-zero sum (the 1000x1000 matmul check returned `16493.4`). Do this in **both** the `themestation` and `instantmesh` envs.
([Milestone 1, Blocker 1](docs/milestones/01-baseline-original-experiment.md#blocker-1--the-pinned-pytorch-silently-computes-garbage-on-this-gpu); [Milestone 3, install recipe](docs/milestones/03-instantmesh-standalone.md#the-install-recipe-cannot-be-followed-as-written))

### 2. The `themestation` env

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
- Six shell scripts end with a bare `\` and no trailing newline (`scripts/run_{coarse3d_video,optimization,optimization_resume,render_init_images}.sh`, `dreambooth/scripts/run_train_{init,reference}.sh`); threestudio dies with `unexpected keyword argument '\'`. Append a newline (already done in this fork; relevant if you re-sync from upstream).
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

([Milestone 1, dependency pins and exact commands](docs/milestones/01-baseline-original-experiment.md#dependency-pins-that-had-to-change))

### 3. The nerfacc CUDA include fix (required for any fresh coarse-3D fit)

nerfacc and tiny-cuda-nn JIT-compile at import. Two things must both be true:

1. `$CONDA_PREFIX/bin` is first on `PATH` (section 0), so the in-env `nvcc` 12.8 is used, not `/usr/bin/nvcc`.
2. The CUDA include path is visible to the **host C++ compiler**:

```bash
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
```

**`CUDA_HOME` alone is NOT sufficient** — tested, and it still fails with `fatal error: cuda_runtime_api.h: No such file or directory` (preceded by `ImportError: cannot import name 'csrc' from 'nerfacc'`). The header lives in `$CONDA_PREFIX/targets/x86_64-linux/include/`, not the `$CONDA_PREFIX/include/` where torch looks, so it looks like an nvcc problem but is a host-compiler one. A cached `~/.cache/torch_extensions` build hid this for days, so it only bites a fresh fit on a clean checkout or a new asset.
([Milestone 1, Blocker 3 item 3](docs/milestones/01-baseline-original-experiment.md#blocker-3--environment-traps-that-have-nothing-to-do-with-themestation); [Milestone 4, things that will block a reproduction](docs/milestones/04-coarse3d-backend.md#things-that-will-block-a-reproduction))

### 4. Weights and third-party mirrors

The substitutes are listed under [Data](#data); the repo-id changes are already applied in the configs and DreamBooth scripts. The SD weights download on first use. The one manual step is Wonder3D — download the whole repo into `Wonder3D/ckpts/` (2.5 GB) and point the Wonder3D yaml at `./ckpts/`:

```bash
huggingface-cli login
huggingface-cli download flamehaze1115/wonder3d-v1.0 --local-dir Wonder3D/ckpts
```

InstantMesh additionally needs four network dependencies alive: `TencentARC/InstantMesh`, `sudo-ai/zero123plus-v1.2`, `facebook/dino-vitb16`, and rembg's `u2net.onnx` (about 8.8 GB on first use, into `~/.cache` and `~/.u2net`). Archive them before the report. The CLIP similarity metric needs about **600 MB** of weights in `~/.cache/huggingface` (revision pinned in `scripts/measure_concept_similarity.py`; no new package).
([Milestone 1, Blocker 2](docs/milestones/01-baseline-original-experiment.md#blocker-2--the-pretrained-models-no-longer-exist-on-huggingface); [Milestone 3](docs/milestones/03-instantmesh-standalone.md#reproducing-this); [Milestone 6](docs/milestones/06-instantmesh-priors.md#environment-notes))

### 5. The separate `instantmesh` env

InstantMesh pins `diffusers==0.20.2`, `transformers==4.34.1`, `pytorch-lightning==2.1.2`; ThemeStation needs `diffusers==0.19.3`. Hence a second env (`/home/aubuntu/miniforge3/envs/instantmesh/bin/python`); `run.py` calls every stage as a subprocess, so no process needs both pin sets.

- Their README's `torch==2.1.0+cu121` has no `sm_120` kernels and silently returns zeros (section 1). Use torch 2.7.1+cu128.
- Do not install `xformers`; omitting it is safe (`zero123plus/pipeline.py:89` takes `AttnProcessor2_0` on torch >= 2.0).
- InstantMesh's own `requirements.txt` is broken today: accelerate is unpinned, so pip takes a version needing `huggingface_hub` >= 0.23, and `import diffusers` fails with `split_torch_state_dict_into_shards`. Pin `accelerate==0.24.1`; pin `setuptools<81`; add `onnxruntime`. The working recipe is [requirements-instantmesh-blackwell.txt](requirements-instantmesh-blackwell.txt), every deviation annotated.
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

([Milestone 3, install recipe](docs/milestones/03-instantmesh-standalone.md#the-install-recipe-cannot-be-followed-as-written))

**Check the setup:** `pytest tests` (not bare `pytest`, which collects copies under `outputs/` and fails) should report **132 passed**.

---

## Running the experiments

The pipeline is `run.py` (Stage 0 multi-view or InstantMesh mesh, Stage II coarse-3D fit, Stage III DreamBooth priors, Stage IV optimisation, mesh export). Do sections 0-5 first.

### 6. Before every `run.py` invocation

1. **`export CUDA_VISIBLE_DEVICES=0`.** [run.py:656](run.py#L656) calls `os.environ.get("CUDA_VISIBLE_DEVICES").split(",")` unguarded; unset gives `AttributeError: 'NoneType' object has no attribute 'split'` in 0.02 s, and `scripts/run.sh` does not set it. `--gpu_ids` is an **index into** that variable (`run.py:657`), not a physical GPU id. `generate_concept.py` has the same line.
2. **The elevation offset is overridden by the directory name.** `run.py:659-660` replaces `--input_image_elevation_offset` whenever `--test_img_dir`'s last `_`-separated token is numeric: `elevation_0` with an explicit `20` silently gets 0. Use `elevation_20` for the owls.
3. **Pass a fresh `--log_root` per invocation.** [run.py:347](run.py#L347) opens `{log_root}/{prior_key}.txt` with mode `"w"` (default `logs/<obj>.txt`), so a later invocation for the same object destroys the earlier log. It has **already destroyed one training log**: the baseline's Stage IV log, overwritten by a later `--export_mesh` run. Export-only reruns included.
4. **Do not use `--run_batch` if you need the DreamBooth checkpoints.** It injects `--remove_dreambooth_ckpt` into every child ([run.py:562](run.py#L562)), deleting them after inference ([run.py:471-476](run.py#L471)). Run single objects directly.
5. **`obj_name` must not carry a backend tag** (for example `owl_1_instantmesh`): the DreamBooth prompt is derived from it and silently becomes "a 3d model of sks owl instantmesh". Keep `obj_name` bare and separate backends with `--task_name`, and DreamBooth prior sets with `--prior_key` (milestone 6 used `instantmesh1024_owl_1` / `instantmesh256_owl_1` this way, prompt `a 3d model of owl, in the style of sks`).
6. Optional: `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Also export the section 3 variables (`CUDA_HOME`, `CPATH`) and the section 0 `PATH`, or a fresh coarse fit fails.
([Milestone 1, Blocker 3 items 7 to 11](docs/milestones/01-baseline-original-experiment.md#blocker-3--environment-traps-that-have-nothing-to-do-with-themestation); [Milestone 5](docs/milestones/05-stage2-from-instantmesh.md#four-things-that-will-block-or-corrupt-a-reproduction); [Milestone 6](docs/milestones/06-instantmesh-priors.md))

### 7. After every `run.py` invocation: verify artifacts, not messages

`run_bash()` ([run.py:24](run.py#L24), `run.py:24-44`) never inspects `process.returncode`. A failed stage still prints its "... generated!" line and `run.py` moves on. Success messages mean nothing: check the artifact on disk (checkpoint, mesh, image directory, `max_steps=5000` in the log), and read `logs/<obj>.txt`. Run one `--flag` per invocation to see which stage failed. This is how a dash-vs-bash defect (`set -o pipefail` rejected by `/bin/sh`) stayed invisible: the script died in milliseconds while `Coarse3D model of owl_1 generated!` printed. `run_bash` is deliberately left alone, because raising would change all eight stages at once.

A Stage III OOM likewise does not announce itself: the first DreamBooth dies at step 1 of 150 and the next three steps fail with misleading `HFValidationError` / `Instance data ... doesn't exist` / `FileNotFoundError` messages. Scroll up for the OOM.
([Milestone 4, `run_bash` ignores exit codes](docs/milestones/04-coarse3d-backend.md#run_bash-ignores-exit-codes); [Milestone 1, a failure mode worth remembering](docs/milestones/01-baseline-original-experiment.md#a-failure-mode-worth-remembering))

### The two headline runs (`owl_0`, seed 42, about 2 h 19 m each)

These are the two a grader would re-run. Both use the same concept image, cameras, seed and step count; only the backend differs. Set the environment first (section 0 activation line, plus):

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
```

**A. Wonder3D baseline** (`outputs/demo/owl_0`; run on 2026-12-02, 8327 s):

```bash
python run.py --get_multi_view --get_coarse_3d --train_dreambooth --get_optim_3d --export_mesh \
  --coarse_3d_backend wonder3d --obj_name owl_0 \
  --test_img_dir data/concept_images/elevation_20 --input_image_elevation_offset 20 \
  --task_name demo --log_root ./logs/milestone8-owl0-baseline \
  --gpu_ids 0 --seed 42 --port 29521
```

**B. InstantMesh end to end, 256 px views** (`outputs/instantmesh-e2e/instantmesh256_owl_0`; 8354 s). Two prerequisites, then one `run.py` invocation:

```bash
# B1. InstantMesh mesh (instantmesh env; run.py does this itself if the mesh is absent,
#     but B2 needs the mesh before Stage III, so produce it now)
( cd InstantMesh && ~/miniforge3/envs/instantmesh/bin/python run.py \
    configs/instant-mesh-large.yaml ../data/concept_images/elevation_20/owl_0.png --export_texmap )

# B2. the 256 px ortho views that Stage III trains DreamBooth on (themestation env)
python scripts/instantmesh_ortho_views.py \
  --obj InstantMesh/outputs/instant-mesh-large/meshes/owl_0.obj \
  --out-dir Wonder3D/outputs/instantmesh-ortho-256/owl_0 --resolution 256

# B3. the pipeline: InstantMesh coarse fit (1024 px views, written to instantmesh-ortho/),
#     then priors from the 256 px views, then Stage IV and export
python run.py --get_coarse_3d --train_dreambooth --get_optim_3d --export_mesh \
  --coarse_3d_backend instantmesh --obj_name owl_0 \
  --prior_key instantmesh256_owl_0 --views_root ../Wonder3D/outputs/instantmesh-ortho-256 \
  --test_img_dir data/concept_images/elevation_20 --input_image_elevation_offset 20 \
  --task_name instantmesh-e2e --log_root ./logs/milestone7-owl0 \
  --gpu_ids 0 --seed 42 --port 29520
```

`run.py` prints `prior key ... instantmesh256_owl_0` and `views root ... instantmesh-ortho-256` at the top of the console; if it does not, the flags did not take. Do not run B3 into an experiment directory that already exists (section 8). Both runs leave `save/it5000-test` with the 180 test renders that section 10 scores. Both flag sets above are the commands as actually issued on 2026-12-02. Note that `--input_image_elevation_offset 20` is redundant here — `run.py:659-660` derives it from the `elevation_20` directory name anyway — but it is shown because that override is silent, and stating the value makes the intent explicit. The owl_1 baseline's original command is in [Milestone 1](docs/milestones/01-baseline-original-experiment.md#exact-commands-that-reproduce-this).

### 8. The InstantMesh coarse-3D path

```bash
# 1. mesh (instantmesh env), ONE image
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/instantmesh/bin/python run.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20/owl_1.png --export_texmap

# 2. render + fit (themestation env; section 3 exports first)
PATH=~/miniforge3/envs/themestation/bin:$PATH PYTHON=python \
  scripts/run_coarse3d_instantmesh.sh owl_1 0 30000 \
  InstantMesh/outputs/instant-mesh-large/meshes/owl_1.obj
```

`run.py --get_coarse_3d --coarse_3d_backend instantmesh` does both steps itself; the two above are for running them separately.

- **A second coarse fit into an existing experiment directory is not picked up.** Lightning does not overwrite the checkpoint; the second fit lands as `epoch=0-step=5000-v1.ckpt`, which nothing reads, so consumers would keep the first fit's geometry. `run_coarse3d_instantmesh.sh` therefore refuses (exit 3) and names the exp dir to remove. The view directory, by contrast, is overwritten in place.
- The renderer (`scripts/instantmesh_ortho_views.py`) still requires a CUDA GPU (nvdiffrast `RasterizeCudaContext`).
- The InstantMesh mesh is not bit-reproducible even with `--seed` (two `owl_1` runs: 5,609,376 B vs 5,623,298 B). Compare distributions or fix one mesh and reuse it.
- `run.py` applies `resize_foreground(image, 0.85)` to every input not run with `--no_rembg`; any opaque RGB input (including Stage I DreamBooth output) goes through rembg. `onnxruntime` is required (`import rembg` is top-level at `run.py:5`).
- VRAM: a bare InstantMesh `run.py` prints no memory number; go through `scripts/instantmesh_vram_wrap.py`. Nothing can run co-resident with it (22,553 MiB of 24,463).

([Milestone 4](docs/milestones/04-coarse3d-backend.md#reproducing-this); [Milestone 3](docs/milestones/03-instantmesh-standalone.md#output-format-and-runpy-behaviour))

### 9. Stage II and later (memory and disk)

- Stage II fits in 24 GB only with the fp16 guidance, `LoRAAttnProcessor2_0`, the ContextualLoss 64x64 cap (`THEMESTATION_CX_MAX_FEATURE_SIZE=0` restores the original maths) and checkpointed isosurface evaluation (`THEMESTATION_ISOSURFACE_CHECKPOINT=0` disables). These are already in the code.
- Disk: about **15 GB per asset**, almost all Stage III. `--remove_dreambooth_ckpt` deletes them after Stage IV; leave it off while iterating, on for the final run. Stage I generation writes about 37 GB of checkpoints before cleanup.
- Output lands in five roots (`Wonder3D/outputs/`, `Wonder3D/instant-nsr-pl/exp/`, `dreambooth/ckpt/` and `data/`, `outputs/<task>/<obj>/`, `outputs_video/<task>/<obj>/`), all gitignored. Curated results go in `results/`. The pipeline also writes `owl_<id>` renderings into the tracked `data/` tree; `.gitignore` covers them.
- The `owl_1` hybrid and two-arm commands (Stage IV only, from an existing coarse fit) are in [Milestone 5](docs/milestones/05-stage2-from-instantmesh.md#reproducing-this) and [Milestone 6](docs/milestones/06-instantmesh-priors.md#reproducing-the-scores), each with its own `--log_root`.

([Milestone 1, fitting Stage II into 24 GB](docs/milestones/01-baseline-original-experiment.md#fitting-stage-ii-into-24-gb))

### 10. Reproducing the scores

```bash
python scripts/measure_concept_similarity.py --concept data/concept_images/elevation_20/owl_0.png \
  --renders outputs/instantmesh-e2e/instantmesh256_owl_0/save/it5000-test
python scripts/measure_concept_similarity.py --concept data/concept_images/elevation_20/owl_0.png \
  --renders outputs/demo/owl_0/save/it5000-test
```

Then pair by camera index. For `owl_1`, repeat with `--concept .../owl_1.png` and renders under `outputs/instantmesh-priors-256/instantmesh256_owl_1/...`, `outputs/instantmesh-priors-1024/instantmesh1024_owl_1/...`, `outputs/demo/owl_1/...` and `outputs/instantmesh/owl_1/...`. Needs the ~600 MB CLIP weights from section 4; runs on CPU, deterministic.
([Milestone 6, reproducing the scores](docs/milestones/06-instantmesh-priors.md#reproducing-the-scores); [Milestones 7-8](docs/milestones/07-08-full-pipeline-and-comparison.md#reproducing-the-scores))

---

## Where things are

| path | what it holds |
|---|---|
| [results/](results/) | curated, tracked artifacts per milestone; **[results/README.md](results/README.md) lists every file and what it shows**. `outputs*/` and `logs/` are gitignored |
| [docs/milestones/](docs/milestones/) | per-milestone detail: measurements, blockers, exact commands (links in the modifications section above) |
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | earlier standalone copy of the setup and run sections; kept for reference, this README is canonical |
| [run.py](run.py) | the pipeline driver, including `--coarse_3d_backend {wonder3d,instantmesh}` |
| `scripts/` | coarse-3D fit, ortho-view renderer, VRAM wrappers, CLIP similarity and other measurements |
| [tests/](tests/) | the 132-test suite |
| [requirements-blackwell.txt](requirements-blackwell.txt), [requirements-instantmesh-blackwell.txt](requirements-instantmesh-blackwell.txt) | the working pin sets for the two envs, deviations annotated |
| `outputs/<task>/<obj>/`, `outputs_video/`, `Wonder3D/outputs/`, `Wonder3D/instant-nsr-pl/exp/`, `dreambooth/ckpt/`, `logs/` | where the pipeline writes (all gitignored) |

---

## Progress Tracker

### Milestones

- [x] Environment set up, original pipeline runs end to end (Wonder3D baseline) — 2026-11-29, [M1](docs/milestones/01-baseline-original-experiment.md)
- [x] Baseline results for our test set — both owls done ([M1](docs/milestones/01-baseline-original-experiment.md), [M7-8](docs/milestones/07-08-full-pipeline-and-comparison.md))
- [x] InstantMesh installed and run standalone on our concept images — 2026-11-30, both owls in 69 s, [M3](docs/milestones/03-instantmesh-standalone.md)
- [x] InstantMesh added as a coarse-3D backend in `run.py` — 2026-11-30, `--coarse_3d_backend {wonder3d,instantmesh}`, [M4](docs/milestones/04-coarse3d-backend.md)
- [x] Stage II accepts the new initial 3D — 2026-12-01, 5000 steps in 1 h 53 m from the InstantMesh checkpoint, unmodified. A **hybrid** run (InstantMesh-initialised, Wonder3D-supervised), so it shows acceptance, not improvement; [M5](docs/milestones/05-stage2-from-instantmesh.md)
- [x] Rendering / DreamBooth steps work with the new initial 3D — 2026-12-02, both resolution arms exit 0. **Steps work; quality not fully recovered** (see findings 2-3 above); [M6](docs/milestones/06-instantmesh-priors.md)
- [x] Full pipeline end to end with the new backend — 2026-12-02, one invocation on `owl_0`, 2 h 19 m 14 s, textured mesh exported, CLIP 0.8185; [M7-8](docs/milestones/07-08-full-pipeline-and-comparison.md)
- [x] Comparison against the Wonder3D baseline (qualitative + runtime) — 2026-12-02, see findings 1 and 4 above; [M7-8](docs/milestones/07-08-full-pipeline-and-comparison.md)
- [ ] Final report / presentation


## Notes & Known Issues

Open issues only — things fixed along the way are recorded in the milestone write-ups, not here.

**Still present in the code (upstream behaviour we left alone):**

- **`run_bash()` never checks `returncode`** ([run.py:24](run.py#L24)). Every failed stage still prints its "... generated!" line. Raising would change all eight stages at once, so it stays; verify artifacts instead ([section 7](#7-after-every-runpy-invocation-verify-artifacts-not-messages)).
- **The Stage IV log is opened with mode `"w"`** ([run.py:347](run.py#L347)), so a second invocation for the same object overwrites it. This already destroyed the `owl_1` baseline's training log permanently — `logs/owl_1.txt` is the later export-only run. Pass a fresh `--log_root` every time ([section 6](#6-before-every-runpy-invocation)).
- **`CUDA_VISIBLE_DEVICES` is dereferenced unguarded** (`run.py:656`, same line in `generate_concept.py`), and `--input_image_elevation_offset` is silently overridden by the `--test_img_dir` name (`run.py:659-660`). Both are section 6 items.
- **`--run_batch` deletes the DreamBooth checkpoints** it produces ([run.py:562](run.py#L562), [471](run.py#L471)). Run single objects.
- **Stage II's checkpoint loader falls back to `strict=False`** (`threestudio/systems/base.py:343-348`), so a mismatched coarse checkpoint can be *silently ignored* rather than rejected. Covered by tests, not fixed in the loader.

**Limits on the results themselves:**

- **The pretrained weights are substitutes.** The original Hugging Face repos 404, so no run here is byte-identical to the paper's ([Data](#data)).
- **The InstantMesh mesh is not bit-reproducible** even with `--seed` (two `owl_1` runs: 5,609,376 B vs 5,623,298 B). Fix one mesh and reuse it, or compare distributions.
- **n = 2 assets, one seed each**, and the two were not produced identically — see the limits paragraph under [Results at a glance](#results-at-a-glance).

Hardware throughout: RTX 5090 Laptop 24 GB / `sm_120`, Ubuntu 24.04, torch 2.7.1+cu128, CUDA 12.8 toolkit in-env ([Environment setup](#environment-setup)).

---

## Credits

- **ThemeStation:** Zhenwei Wang, Tengfei Wang, Gerhard Hancke, Ziwei Liu, Rynson W.H. Lau. [Project page](https://3dthemestation.github.io/) | [Paper](https://arxiv.org/abs/2403.15383)
- **InstantMesh:** [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh)
- **CRM:** [thu-ml/CRM](https://github.com/thu-ml/CRM)
- **Wonder3D**, **threestudio**, **Diffusers DreamBooth**, **Objaverse rendering:** see the original [README.md](README.md#acknowledgments)





# ThemeStation: Generating Theme-Aware 3D Assets from Few Exemplars

## NEWS: 
- [Sep. 2024] Welcome to follow [Phidias](https://rag-3d.github.io/), our new 3D generative model that supports fast theme-aware 3D-to-3D. Code will be released soon at [here](https://github.com/3DTopia/Phidias-Diffusion).

- [Apr. 2024] ThemeStation has been accepted to SIGGRAPH 2024!


https://github.com/3DThemeStation/ThemeStation/assets/158151171/cbd2b81b-b224-4bac-92fd-4f612df77172


### [Project page](https://3dthemestation.github.io/) |   [Paper](https://arxiv.org/abs/2403.15383) | [Video](https://www.youtube.com/watch?v=q6afxQXRl_o)

<!-- <br> -->
[Zhenwei Wang](https://zhenwwang.github.io/), [Tengfei Wang](https://tengfei-wang.github.io/), [Gerhard Hancke](https://rfidblog.org.uk/), [Ziwei Liu](https://liuziwei7.github.io/) and [Rynson W.H. Lau](https://www.cs.cityu.edu.hk/~rynson/).
<!-- <br> -->

## Abstract
>Real-world applications often require a large gallery of 3D assets that share a consistent theme. While remarkable advances have been made in general 3D content creation from text or image, synthesizing customized 3D assets following the shared theme of input 3D exemplars remains an open and challenging problem. In this work, we present ThemeStation, a novel approach for theme-aware 3D-to-3D generation. ThemeStation synthesizes customized 3D assets based on given few exemplars with two goals: 1) unity for generating 3D assets that thematically align with the given exemplars and 2) diversity for generating 3D assets with a high degree of variations. To this end, we design a two-stage framework that draws a concept image first, followed by a reference-informed 3D modeling stage. We propose a novel dual score distillation (DSD) loss to jointly leverage priors from both the input exemplars and the synthesized concept image. Extensive experiments and user studies confirm that ThemeStation surpasses prior works in producing diverse theme-aware 3D models with impressive quality. ThemeStation also enables various applications such as controllable 3D-to-3D generation.

## Overview
<div class="half">
    <img src="figures/overview.png" width="1080">
</div>



## Todo (Latest update: 2024/04/26)
- [x] **Release rendering code**
- [x] **Release StageI code for concept image generation**
- [x] **Release StageII code for reference-informed 3D assets modeling**
- [ ] **Update our code to support more powerful image-to-3d models, such as InstantMesh/CRM to obtain the initial 3D**



## Installation
- Setup:
```bash
    conda create -n themestation python==3.10
    conda activate themestation
    pip install -r requirements.txt
    pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
```


- We use [Wonder3D](https://github.com/xxlong0/Wonder3D?tab=readme-ov-file) to obtain the initial 3D model.
    - Download the [checkpoints](https://connecthkuhk-my.sharepoint.com/:f:/g/personal/xxlong_connect_hku_hk/EgSHPyJAtaJFpV_BjXM3zXwB-UMIrT4v-sQwGgw-coPtIA) into folder `Wonder3D/ckpts`.
    - Make sure you have the following models.
    ```bash
    Wonder3D
    |-- ckpts
        |-- unet
        |-- scheduler.bin
        ...
    ```

- (Optional, Recommended) Install ninja to speed up the compilation of CUDA extensions:
```bash
    pip install ninja
```


- (Optional) tiny-cuda-nn installation might require downgrading pip to 23.0.1

- [Stable Diffusion](https://huggingface.co/models?other=stable-diffusion). We use diffusion prior from a pretrained 2D Stable Diffusion 2.1 model. To start with, you may need a huggingface [token](https://huggingface.co/settings/tokens) to access the model, or use `huggingface-cli login` command.


## Preparation 
- Place reference 3D models under `data/reference_models/models` and install [Blender3.2.2](https://download.blender.org/release/Blender3.2/)

- Render images for generating concept images:
```bash
    cd data/reference_models
    sh render_script/render_single_concept.sh obj_file_name blender_path elevation
    # For example:
    # sh render_script/render_single_concept.sh 20 owl.glb ~/blender-3.2.2-linux-x64/blender
```

- Render images for learning reference prior:
```bash
    # RGB
    cd data/reference_models
    sh render_script/render_single_ref_rgb.sh obj_file_name blender_path

    # Normal (optional)
    cd data/reference_models
    sh render_script/render_single_ref_normal.sh obj_file_name blender_path
    
    # For example:
    # sh render_script/render_single_ref_rgb.sh owl.glb ~/blender-3.2.2-linux-x64/blender
```

- Make sure you have the following files.
```bash
ThemeStation
| -- data
    | -- reference_models
        | -- renderings
            | -- elevation_n (used to generate concept images with elevation = n)
                | -- object_name
                    | -- 000.png
                    ...
            | -- elevation_rand (used to learn reference prior)
                | -- object_name
                    | -- 000.png
                    ...
                    | -- normals_000_0001.png (optional)
                    ...
```

## Inference 
### Stage I: Concept image generation

> For now, you can simply use [Freepik-reimagine](https://www.freepik.com/pikaso/reimagine) for concept image generation given the rendered front view of a given 3D exemplar.

We also show the steps as introduced in our paper below:
- to generate concept images, run:
```bash
    cd dreambooth
    sh scripts/generate_concept.sh 20 # 20 is elevation, edit this template for you own data

    # for controllable-3D-to-3D using text run:
    sh scripts/generate_concept_control.sh 20
    # results are saved to `dreambooth/outputs/...`
```

- select the concept images you like and remove their background using [Clipdrop](https://clipdrop.co/remove-background) or Photoshop and put the final concept images (with transparant background) under `data/concept_images`

### Stage II: Reference-informed 3D asset modeling

Run ThemeStation to generate a final 3D model given the concept image and reference model.

- run a specific concept image
```bash
    sh scrips/run.sh # edit this template script for your own data
```

- run a batch of concept images
```bash
    sh scrips/run_batch.sh # edit this template script for your own data
```

- export mesh
```bash
    sh scripts/export_mesh.sh # edit this template script for your own data
```




## Citation
If you find this code helpful for your research, please cite:
```
@article{wang2024themestation,
        title={ThemeStation: Generating Theme-Aware 3D Assets from Few Exemplars}, 
        author={Zhenwei Wang and Tengfei Wang and Gerhard Hancke and Ziwei Liu and Rynson W.H. Lau},
        booktitle={ACM SIGGRAPH},
        year={2024}
  }
```

## Acknowledgments
We have intensively borrowed codes from the following repositories. Many thanks to the authors for sharing their codes.
- [threestudio](https://github.com/threestudio-project/threestudio)
- [Wonder3D](https://github.com/xxlong0/Wonder3D)
- [Diffusers-DreamBooth](https://github.com/huggingface/diffusers/tree/main/examples/dreambooth)
- [Objaverse Rendering](https://github.com/allenai/objaverse-rendering)
