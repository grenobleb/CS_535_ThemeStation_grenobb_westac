> Milestone 4: InstantMesh wired in as a coarse-3D backend (`--coarse_3d_backend instantmesh`), Option B render-and-fit, frame conventions, VRAM. Back to the [project README](../../CS535_README.md).

## Milestone 4 — InstantMesh as a coarse-3D backend

> Run date **2026-11-30**, `owl_1`, mesh from milestone 3
> (`InstantMesh/outputs/instant-mesh-large/meshes/owl_1.obj`). `run.py --get_coarse_3d` can now
> produce its checkpoint from InstantMesh, **with nothing downstream changed** (Stage II, DSD
> configs, three render scripts). Artifacts in
> [results/milestone4-instantmesh-coarse3d/](../../results/milestone4-instantmesh-coarse3d/).

### Headline

`run.py --coarse_3d_backend {wonder3d,instantmesh}` (default `wonder3d`) now yields a checkpoint
**structurally identical** to the baseline's (same state-dict keys and shapes, 7 `model.geometry.*`
and 6 `model.texture.*` entries, different weights), in a separate experiment directory so the
baseline is never overwritten. **This proves the mechanism on one asset; it is not a quality
comparison** (milestone 8, after milestone 7's full pipeline). Reading the code *reversed* the
milestone-3 plan.

### Option A was the obvious approach, and the code rejected it

Option A was `shape_init: "mesh:<path>"` (already implemented in `implicit_sdf.py`) plus deleting
the `raise Exception` at [themestation.py:98](../../threestudio/systems/themestation.py#L98), to keep
InstantMesh's baked UV texture. But
[`threestudio/systems/base.py:261-350`](../../threestudio/systems/base.py#L261-L350) does **two**
conversions from the same instant-nsr-pl checkpoint:

| config key | state-dict prefix | restores |
|---|---|---|
| `geometry_convert_from` | `model.geometry` | SDF hash encoding + MLP |
| `material_convert_from` | `model.texture` | `neural-radiance-material` colour field |

[configs/theme-station-optimization.yaml](../../configs/theme-station-optimization.yaml) marks **both**
required (`???`). `shape_init` fits an SDF to a mesh and says nothing about colour, so under Option
A the material network would initialise randomly and **all of InstantMesh's baked texture would be
discarded**. Rejected on merit.

**Option B (chosen):** render the mesh into the six-view orthographic directory `instant-nsr-pl`
already consumes and run the **unchanged** fit:

```
concept image ──(instantmesh env)──> textured .obj + .mtl + 1024² texture .png
   ──(themestation env) ortho view renderer──> 6 × {rgb, normals+mask, masked_colors}
   ──> instant-nsr-pl launch.py (UNCHANGED) ──> epoch=0-step=5000.ckpt ──> Stage II / DSD ALL UNCHANGED
```

B is not a retreat: the baseline fits six *independently sampled* 256×256 diffusion images that
disagree with each other, with *predicted* normals; B gets mutually consistent 1024×1024 views with
*exact* normals. Compare `ortho_views_wonder3d_baseline.png` with
`ortho_views_instantmesh_rz-90.png` in the results folder. **Option C**, deliberately not taken,
writes the two state dicts directly (SDF fitted to the mesh's ground-truth SDF via `pysdf`, colour
MLP fitted to texture samples), removing the ~5 min fit; it is custom code against two hard-coded
prefixes, worth writing only once there is an end-to-end run to check it against.

### The frame conventions, measured rather than assumed

**Target (Wonder3D / instant-nsr-pl)**, from `Wonder3D/instant-nsr-pl/datasets/fixed_poses/`
(OpenGL world→camera matrices, camera centre `C = -Rᵀt`): `000_front_RT.txt` → `(0, -1.3, 0)`
(**front = −Y**), `000_right_RT.txt` → `(+1.3, 0, 0)` (**right = +X**). So **Z-up, front −Y, right
+X** (Blender/Objaverse).

**Source (InstantMesh)**, from
[`InstantMesh/src/utils/camera_util.py:47-59`](../../InstantMesh/src/utils/camera_util.py#L47-L59):
`x = r·cos(az)·cos(el)`, `y = r·sin(az)·cos(el)`, `z = r·sin(el)`, `up_world = (0,0,1)`, the six
views at azimuth 30…330 relative to an input at `(+r, 0, 0)`: **Z-up, front +X**. `owl_1.obj`
(42,962 verts) extents X 1.157, Y 1.236, **Z 1.997** (the height).

The correction is one rotation about Z taking `+X → −Y`: **`Rz(-90°)`, i.e. `(x, y, z) → (y, -x,
z)`.** The sign was **settled by looking, not reasoning** (`Rz(±90°)` differ by 180° and arguing
about handedness gives a confident answer that is wrong half the time): rendered at both signs,
`ortho_views_instantmesh_rz-90.png` has `front` showing the face, blue vest and gold belt matching
`data/concept_images/elevation_20/owl_1.png` (and `right`/`left` faces pointing image-left/right as
the ±X cameras require), while `…_rz+90.png` shows the back in `front`. Left/right **cannot** swap
independently of front/back (that is a reflection, which no Z rotation produces); a mirrored view
set means a mirrored mesh, a different failure. The only discriminator is front-versus-back.

### Framing: the subject must span 1.5 world units

`get_ortho_ray_directions_origins`
([`ray_utils.py:25-37`](../../Wonder3D/instant-nsr-pl/models/ray_utils.py#L25-L37)) builds ray origins as
`((i/W) - 0.5) * 2`, so the orthographic frame spans **2 world units**. The baseline's 256×256 `owl_1`
views have alpha bboxes front x [64,191] y [32,223] (w 0.500, **h 0.750**), right x [71,192] y
[32,222] (0.477 × 0.746), back x [64,191] y [32,223] (0.500 × 0.750): 192/256 = **0.750**, the
`cropsize-192` convention. So the subject spans **1.5 world units** centred on the origin; for
`owl_1`, scale `1.5 / 1.997 = 0.751`. The renderer's `--verify` measures **0.7500 on all six views**.

**0.75 is the owl's number, not universal.** `canonicalize_vertices` scales the *largest* bbox extent
to 1.5 but the rendered height is the *Z* extent; they coincide only for a taller-than-wide subject.
A wider subject (e.g. `data/concept_images/elevation_0/fantastical_diorama_{0,1}.png`) *correctly*
renders shorter. So `render_ortho_views` returns `expected_height_fraction` (Z extent / 2) and
`--verify` checks against that (printed as `expected height fraction:`); `verify_view_dir`'s 0.75
default is kept only for baseline framing.

### Normals are stored in the *front* camera's frame

`Wonder3D/instant-nsr-pl/datasets/ortho.py` loads normals with `normal_system='front'`. For PNG
value `n_png` and the front pose's OpenGL rotation `R_front`: `n_world = R_frontᵀ · n_png`, i.e.
`n_png = R_front · n_world` (the two OpenGL↔OpenCV `diag(1,-1,-1)` flips cancel). So **all six normal
maps hold world normals rotated into the front camera's frame**, as Wonder3D's diffusion emits
them; the renderer must *not* write per-view camera-space normals. Getting this wrong gives a fit
that converges to something plausible and subtly wrong, the worst failure mode available.

### What it produces, and what it cost

Two runs of `owl_1` on 2026-11-30; figures name which, as they are not interchangeable. **run 1**
(≈20:59 → 21:08) was **cold**: `nerfacc`'s CUDA extensions not yet JIT-compiled. **run 2**
(≈21:25 → 21:30) was the VRAM re-measurement via
[`scripts/launch_vram_wrap.py`](../../scripts/launch_vram_wrap.py), **warm** (JIT cached).

| | value | from | how measured |
|---|---|---|---|
| render resolution | **1024×1024** | both | (256 was Zero123++'s diffusion resolution, not an instant-nsr-pl limit) |
| NeuS training (5000 it) | **4 min 52 s** (292 s), ~17 it/s | run 1 | instant-nsr-pl's progress bar |
| whole script, **cold** | **8 min 58 s** (538 s) | run 1 | wall clock, `scripts/run_coarse3d_instantmesh.sh` |
| whole script, **warm** | **328 s** | run 2 | wall clock around the launch and the `PEAK_` line |
| first-run CUDA JIT cost | **≈3 min 30 s** (538 − 328 s) | difference | not timed in isolation |
| final test PSNR | **26.08** | run 1 | instant-nsr-pl's test metric |
| checkpoint keys | 7 `model.geometry.*`, 6 `model.texture.*` | run 1 | compared to the baseline ckpt |

Warm, the script costs ~36 s more than training (render + startup); **cold, ~3.5 min more still**,
the `nerfacc`/nvdiffrast JIT at import (reproduction blocker 1 below). The ≈210 s residual is
inexact: run 1 was timed from the shell, run 2 around the launch (possibly excluding trailing
test/export). Time `import nerfacc` with `~/.cache/torch_extensions` moved aside for an exact
number. Against the baseline's **67 s + ~6 min** and milestone 3's **~35 s**, the two paths are
close, and Stage IV dominates anyway.

The turntable (`turntable_coarse_instantmesh.mp4`, `turntable_contact_sheet.png`) shows an upright,
closed, correctly oriented owl (face forward at 0°, vest and belt intact, clean silhouette); the
back is a smooth featureless brown, as in the mesh itself. The fit reproduced its input; repairing
the back is Stage II's job.

### VRAM, and three things not to misread about it

Via [`scripts/launch_vram_wrap.py`](../../scripts/launch_vram_wrap.py) (in-process torch counters) plus a
1 s whole-GPU `nvidia-smi` sampler:

| probe | peak | meaning |
|---|---|---|
| `torch.cuda.max_memory_allocated` | **2,772 MiB** | live tensors |
| `torch.cuda.max_memory_reserved` | **15,686 MiB** | caching-allocator pool |
| whole-GPU `nvidia-smi`, 1 s | **≥ 15,607 MiB** | **a floor, not a peak** |

- **(a)** The `nvidia-smi` figure reads *below* torch's reserved, impossible for a true peak (whole-GPU
  must exceed reserved + the 595 MiB context), so the sampler provably missed it. Quote it only as
  "≥ 15,607 MiB, 1 s sampling, lower bound".
- **(b)** Comparing 15,686 MiB with the earlier ~21 GB figures is an assumption, not a measurement
  (unknown how those were taken). Do not call it headroom without re-measuring both with one probe.
- **(c)** Reserved is the footprint on this card; allocated is the true need. The 5.7× ratio is
  caching-allocator growth from variable-size ray-sampling tensors, filling what is free, so
  reserved is an **upper bound** on the requirement. Only 2.8 GiB is ever live, so a smaller card
  plausibly runs this fit, an inference not tested.

### Reproducing this

```bash
# 1. mesh (instantmesh env), ONE image (a directory also works and meshes every image in it)
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/instantmesh/bin/python run.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20/owl_1.png \
  --export_texmap        # run.py does not pass --save_video; add it for the preview

# 2. render + fit (themestation env). Env bin FIRST on PATH, CUDA_HOME and CPATH are required, see below
cd /path/to/repo
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
PATH=~/miniforge3/envs/themestation/bin:$PATH PYTHON=python \
  scripts/run_coarse3d_instantmesh.sh owl_1 0 30000 \
  InstantMesh/outputs/instant-mesh-large/meshes/owl_1.obj

# or through the pipeline driver, which does both (mesh generation included):
python run.py --test_img_dir data/concept_images/elevation_20 --obj_name owl_1 \
  --gpu_ids 0 --get_coarse_3d --coarse_3d_backend instantmesh \
  --task_name demo --seed 42 --port 30000

# the renderer alone (no network loaded, but it still REQUIRES a CUDA GPU: nvdiffrast RasterizeCudaContext)
python scripts/instantmesh_ortho_views.py --obj <mesh.obj> --out-dir <dir> --verify
# --resolution 1024, --z-rotation-deg -90 are the defaults
```

#### Things that will block a reproduction

1. **A fresh `nerfacc` JIT needs the env's `nvcc` first on `PATH` AND the CUDA include path; both,
   or it fails.** `nerfacc` JIT-compiles CUDA at *import* using the **first `nvcc` on `PATH`**, and
   `/usr/bin/nvcc` (CUDA 12.0) rejects `compute_120`; setting `PYTHON=` alone is not enough. That is
   necessary but **not sufficient**: without `CUDA_HOME="$CONDA_PREFIX"` *and*
   `CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"` the build dies with `ImportError:
   cannot import name 'csrc' from 'nerfacc'` and then `fatal error: cuda_runtime_api.h: No such
   file or directory`; `CUDA_HOME` alone still fails. Full write-up under
   [Blocker 3](01-baseline-original-experiment.md#blocker-3--environment-traps-that-have-nothing-to-do-with-themestation), item 3.
   It hits any fresh fit on a clean checkout; a cached `~/.cache/torch_extensions` build hides it.
2. **A second coarse fit into an existing experiment directory is not picked up.** Lightning does
   not overwrite the checkpoint; the second fit lands as `epoch=0-step=5000-v1.ckpt`, which nothing
   reads, so every consumer would keep the **first** fit's geometry. `run_coarse3d_instantmesh.sh`
   therefore **refuses (exit 3)** and names the exp dir to remove. The view directory, by
   contrast, *is* overwritten in place.
3. **`scripts/run_coarse3d_instantmesh.sh` is git-ignored** by the bare `*.sh` rule at
   `.gitignore:269`; commit with `git add -f scripts/run_coarse3d_instantmesh.sh`.
4. **The InstantMesh mesh is not bit-reproducible, and seeding does not fix it.** `InstantMesh/run.py`
   does seed (`--seed`, default 42, `seed_everything`), yet two runs of `owl_1` gave 5,609,376 B and
   5,623,298 B, so the residual non-determinism is in the CUDA kernels. Two runs of the "same"
   configuration give different meshes and therefore different coarse-3D checkpoints: for
   milestone 8 compare distributions or fix one mesh and reuse it.

#### `run_bash` ignores exit codes

[`run_bash()` in run.py](../../run.py#L24-L44) `Popen`s the command and **never inspects
`process.returncode`**. Every pipeline stage goes through it, so **a failed stage still prints its
"… generated!" line and `run.py` moves on**; only the log and whether the output file exists
distinguish success from a crash. This is how a real defect here stayed invisible: `run.py`
invoked `scripts/run_coarse3d_instantmesh.sh` with `sh`, and `/bin/sh` is **dash**, which rejects
the script's `set -o pipefail` (`set: Illegal option -o pipefail`). It died in milliseconds, yet
`Coarse3D model of owl_1 generated!` printed and a video of a never-written checkpoint was
rendered. Fixed by invoking it with `bash`; `tests/test_instantmesh_ortho.py` asserts on the composed
command string. `run_bash` is **deliberately left alone** (raising would change all eight stages at
once): *success messages mean nothing; check for the artifact.*

### What this milestone deliberately does not do

**Backend isolation stops at the coarse-3D stage.** `coarse3d_ckpt_path(obj_name, suffix, backend)`
gives the backends separate experiment dirs (`mesh-ortho-{obj}` vs `mesh-ortho-instantmesh-{obj}`).
Downstream, three things are keyed on `obj_name` alone and **will overwrite each other** across
backends (deferred to milestone 7): `outputs/rendered_init_images/{obj_name}/`;
`outputs/coarse-3d-model-video/{obj_name}/` (rendered right after the fit,
[run.py:290-291](../../run.py#L290-L291), bare `obj_name`; the manual run sidestepped it with the tag
`owl_1_instantmesh`); and the DreamBooth checkpoint directories.

**Do not tag `obj_name` with the backend.** `run.py` derives the DreamBooth prompt by stripping
numeric segments (`" ".join(x for x in obj_name.split("_") if not x.isnumeric())`), so
`owl_1_instantmesh` silently becomes *"a 3d model of sks owl instantmesh"*. Isolate in the output
paths, not the asset name.

Also left alone: **`datasets/ortho.py:189` hardcodes six `view_types`** though `fixed_poses/` ships
**nine** (`back_left`, `back_right`, `top` unused); three more consistent views, one from above where
single-image reconstruction is weakest, would help, but it edits shared baseline code and would
void the milestone-8 comparison. Stage II, `themestation.py:98`, the DSD configs and `implicit_sdf.py`
are untouched.

### Tests

`tests/test_instantmesh_ortho.py` has **36 tests**: the renderer's transform, framing and output
layout, the shell command `run.py` composes, the `--coarse_3d_backend` default and its forwarding
through `--run_batch`, and a `bash -n` parse of `scripts/run_coarse3d_instantmesh.sh`. The repo had no
test infrastructure before (`conftest.py` and a `pytest<9` pin in `requirements-blackwell.txt` are
new). **Run from the repo root** (cwd-dependent: `FIXED_POSES` and the `scripts.`/`run` imports):

```bash
cd /path/to/repo && python -m pytest tests/ -q
```

GPU tests skip without CUDA; the nine needing the InstantMesh owl mesh skip when `InstantMesh/`
(git-ignored) is absent, as on a fresh clone, as does the checkpoint-contract test until the fit
has run.

---

