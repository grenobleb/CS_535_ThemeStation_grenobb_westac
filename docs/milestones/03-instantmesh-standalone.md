> Milestone 3: InstantMesh installed and run standalone on our concept images (install blockers, measurements, output format, quality). Back to the [project README](../../CS535_README.md).

## Milestone 3 — InstantMesh standalone

> Run date **2026-11-30**. InstantMesh `instant-mesh-large` on
> `data/concept_images/elevation_20/{owl_0,owl_1}.png`, the baseline's own inputs. InstantMesh
> **on its own**; nothing in `run.py` or Stage II was touched.

### Headline

InstantMesh works here and produces a clean textured mesh, but its published install recipe fails
for the same reasons ThemeStation's did and its `requirements.txt` no longer resolves to a working
env: **six things had to change before it ran once**. It replaces Wonder3D's multi-view step (67 s)
plus the instant-nsr-pl fit (~6 min) with one ~35 s pass, **~7 min to 35 s**, but Stage IV dominates
end-to-end time by an order of magnitude, so speed is not the reason to prefer it; the *quality* of
the mesh Stage IV starts from is (milestone 8).

### The install recipe cannot be followed as written

Their README says `pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url
.../cu121` and `pip install xformers==0.0.22.post7`. Both are wrong on this hardware:

1. **`torch 2.1.0+cu121` has no `sm_120` kernels** and, as in Blocker 1, **silently returns
   zeros**. Use `torch 2.7.1+cu128` and verify `get_arch_list()`; ours reports
   `['sm_75','sm_80','sm_86','sm_90','sm_100','sm_120','compute_120']` and a non-zero matmul.
2. **xformers aborts on Blackwell** (measured in milestone 1, see
   [xformers is unusable on Blackwell](01-baseline-original-experiment.md#xformers-is-unusable-on-blackwell); not re-confirmed here).
   Omitting it is **safe**: `zero123plus/pipeline.py:89` checks `torch.__version__ >= '2.0'` *first*
   and takes `AttnProcessor2_0`, reaching `is_xformers_available()` at `:91` only on older torch, and
   every xformers reference in the repo is guarded. (The `XFormersAttnProcessor` preference at
   `pipeline.py:185-186` sits in `DepthControlUNet.__init__`, built only by `add_controlnet`
   (`:317-320`), which has **no call site** in the repo, so it is unreachable at inference.)

| # | problem | cause | fix |
|---|---|---|---|
| 3 | `ModuleNotFoundError: No module named 'pip'` | `conda create -n <env> python=3.10` installs no pip | `conda install -y -n <env> pip` |
| 4 | `ImportError: cannot import name 'split_torch_state_dict_into_shards'` on `import diffusers` | `transformers==4.34.1` → `tokenizers==0.14.1` caps `huggingface_hub<0.18`, but **accelerate is unpinned**, so pip takes 0.32.1, which needs hub ≥ 0.23 | pin `accelerate==0.24.1` |
| 5 | `No module named 'pkg_resources'`, then `'onnxruntime'` | `setuptools>=81` dropped `pkg_resources`; `rembg` declares no runtime | pin `setuptools<81`, add `onnxruntime` |

Fix 4 means **InstantMesh's `requirements.txt` was correct when published and is broken now**, from
one unpinned dependency; anyone cloning it today hits it on the first `import diffusers`. The
working recipe is [requirements-instantmesh-blackwell.txt](../../requirements-instantmesh-blackwell.txt),
every deviation annotated.

**Why a separate conda env (`instantmesh`, interpreter
`/home/aubuntu/miniforge3/envs/instantmesh/bin/python`).** InstantMesh pins `diffusers==0.20.2`,
`transformers==4.34.1`, `pytorch-lightning==2.1.2`; ThemeStation needs `diffusers==0.19.3` (its VSD
guidance uses 0.19.3-era `LoRAAttnProcessor`/`AttnProcsLayers`). `run.py` already calls every stage
as a subprocess, so no process has to satisfy both pin sets.

### Measurements

| | cold (first run) | warm |
|---|---|---|
| `hatsune_miku.png` (their example) | 725 s | **37 s** |
| `owl_0` + `owl_1` together | — | **69 s** |

Quote warm numbers for runtime; **cold is almost entirely downloads** (~688 s). The footprint is
**≈ 8.8 GB** (not the ~2.5 GB that was once carried over from Wonder3D by mistake):
`sudo-ai/zero123plus-v1.2` 5.2 GB, `TencentARC/InstantMesh` 3.1 GB, `facebook/dino-vitb16` 343 MB
(all `~/.cache/huggingface/hub/`), `u2net.onnx` (rembg) 168 MB (`~/.u2net/`). **Nothing lands in
`InstantMesh/ckpts/`**: `run.py` calls `hf_hub_download` without `local_dir`. Budget disk outside
the repo.

| run | torch allocated | torch reserved | `nvidia-smi` peak |
|---|---|---|---|
| smoke, 1 image (pre-reboot) | 20,417 MiB | 21,350 MiB | — *(NVML broken)* |
| both owls (pre-reboot) | 20,778 MiB | 21,862 MiB | — *(NVML broken)* |
| **both owls (post-reboot)** | 20,777 MiB | 21,958 MiB | **22,553 MiB** of 24,463 |

Quote the last row (both probes, one run). Torch counters understate whole-GPU use by **595 MiB**
(22,553 − 21,958, 2.7%: CUDA context plus non-torch allocations); run-to-run variance 0.4%.
**InstantMesh-large uses 22.0 GiB of 23.9 GiB, leaving ~1.9 GB**, slightly *more* than Stage II's
21.5 GB (console-recorded baseline): it fits alone but cannot be co-resident with anything
substantial, the constraint milestone 4 designs around.

**`nvidia-smi` NVML breakage (resolved).** Every call failed with `Failed to initialize NVML:
Driver/library version mismatch` (`NVML library version: 595.99` vs loaded module 595.71.05), exit
**18**, no output: a driver update landed without a reboot. CUDA was unaffected, so results kept
coming and looked fine while the only external VRAM instrument was gone. If `nvidia-smi` returns
exit 18, reboot before trusting any memory figure. A reboot (driver 595.99.02, kernel 7.0.0-44)
fixed it.

### Output format and `run.py` behaviour

```
InstantMesh/outputs/instant-mesh-large/
  images/<name>.png    # the Zero123++ six-view grid
  meshes/<name>.obj    # + .mtl + a baked 1024x1024 texture .png  (--export_texmap)
  videos/<name>.mp4    # 120-frame turntable
```

`owl_1.obj` 5.6 MB, `owl_0.obj` 4.6 MB.

- `run.py` accepts a **directory** and globs `png/jpg/webp`, so both owls ran in one load. Unlike
  ThemeStation's, it does **not** parse `CUDA_VISIBLE_DEVICES` (plain `torch.device('cuda')`).
- **Both models are co-resident for all of Stage 1:** `pipeline.to(device)` at line 117 and
  `model.to(device)` (the LRM) at line 130, *before* Stage 1 begins at line 156; `del pipeline` at
  line 188 only helps Stage 2. Peak is both weight sets plus the larger activations, **not**
  `max(Zero123++, LRM)`; do not size a co-resident configuration as if they were serialised.
- **Input handling is fragile:** `os.listdir` is unsorted, only lowercase `.png/.jpg/.webp` match,
  and the output name is `basename.split('.')[0]`, truncating at the **first** dot. Harmless for
  `owl_0.png`, but the project's `*_clipdrop-background-removal.png` images, and any two inputs
  sharing a prefix before their first dot, **silently overwrite each other's mesh**.
- **rembg never ran on our inputs.** `src/utils/infer_util.py:16-18` sets `do_remove = False` for an
  RGBA image whose alpha minimum is below 255; both owls are RGBA 512×512 with alpha extrema
  `(0, 255)`, so `--no_rembg` is unnecessary for already-transparent input. **Untested, not
  retired:** any opaque RGB input (including Stage I DreamBooth output) *will* go through rembg, so
  re-check when feeding a generated concept image in. `onnxruntime` is still required:
  `import rembg` is top-level at `run.py:5` and `rembg.new_session()` runs unconditionally at `:158`.
- `run.py:166` applies `resize_foreground(image, 0.85)` to every input not run with `--no_rembg`
  (crop to alpha bbox, square, re-pad), so the model never sees the file byte-for-byte.

### Quality, and what it implied for Option A vs Option B

The front is strong (blue tunic, gold belt, yellow eyes survive) and the silhouette is clean from
every angle; **the back is a smooth featureless brown**, which single-image reconstruction gives
when the input shows only the front. Repairing that is what Stage II is for. The mesh has a baked UV
texture, not vertex colours. This milestone leaned towards Option A (`shape_init: "mesh:<path>"`),
but **milestone 4 decided Option B, and the reasoning here had the sign backwards**: `shape_init`
initialises geometry only, the texture Stage II inherits comes from a *second* conversion of the
same checkpoint, so under Option A the baked texture is what gets discarded. See
[Milestone 4](04-coarse3d-backend.md#milestone-4--instantmesh-as-a-coarse-3d-backend).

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

# run (weights download on first use, ~8.8 GB, into ~/.cache and ~/.u2net)
git clone https://github.com/TencentARC/InstantMesh.git
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 $IMPY run.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20 \
  --save_video --export_texmap

# VRAM figures: go through the wrapper (a bare run.py prints no memory number)
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 $IMPY ../scripts/instantmesh_vram_wrap.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20 \
  --save_video --export_texmap
```

[`scripts/instantmesh_vram_wrap.py`](../../scripts/instantmesh_vram_wrap.py) reports
`torch.cuda.max_memory_{allocated,reserved}` at exit. **Four network dependencies must stay alive**,
all Blocker-2 risks: `TencentARC/InstantMesh`, `sudo-ai/zero123plus-v1.2`, `facebook/dino-vitb16`
(the config's `encoder_model_name`) and rembg's `u2net.onnx` (all public/ungated or downloaded
successfully 2026-11-30). Archive them before the report.

---

