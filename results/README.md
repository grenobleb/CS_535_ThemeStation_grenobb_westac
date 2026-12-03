# Results

Curated, committable results. Everything the pipeline writes lands under `outputs/`,
`outputs_video/`, `dreambooth/` and `Wonder3D/`, all of which are gitignored — they run to
roughly **15 GB per asset**. This directory is the exception: a small, hand-picked set of
artifacts that are worth keeping in version control so the repo can show its own results.

**Rule of thumb:** only final renders, videos and figures belong here. No checkpoints, no
intermediate renderings, no DreamBooth weights. Keep it to a few MB per run.

To regenerate any of this from a completed run, see `scripts/show_result.sh`.

---

## `milestone1-wonder3d-baseline/owl_1/`

Milestone 1: reproduction of the **unmodified** ThemeStation pipeline (Wonder3D backend), which
is the baseline the InstantMesh/CRM swap will be measured against.

Run on 2026-11-29, seed 42. Concept image `data/concept_images/elevation_20/owl_1.png`,
reference model `data/reference_models/models/owl.glb`. Full notes, including the code changes
that were required to make it run at all, are in
[CS535_README.md](../CS535_README.md#original-experiment-notes-and-results).

| file | what it is |
|---|---|
| `hero.png` | final render, view 0 — RGB on the left, normals on the right |
| `final_views.png` | all 8 final validation views, tiled 4×2 — shows the asset is consistent from every angle, not just the front |
| `turntable_final.mp4` | 180-view turntable of the finished asset (Stage IV, step 5000) |
| `turntable_coarse_stage2.mp4` | the same object after Stage II only — **the before/after pair for `turntable_final.mp4`**, and the clearest single illustration of what Dual Score Distillation adds |
| `convergence.mp4` | validation view 0 every 100 steps, 0 → 5000, step-labelled |

**The exported mesh is deliberately not here.** `sh scripts/export_mesh.sh` produces
`outputs/demo/owl_1/save/it5000-export/` — `model.obj` (14 MB, 70,684 v / 141,364 f), `model.mtl`
and a 1024x1024 `texture_kd.jpg`. It regenerates in 1 min 28 s from the checkpoint, and 14 MB is
large for version control, so it is left out by default. Add it if the team would rather have the
deliverable committed than reproducible — that is a judgement call, not a rule.

Not kept here either (regenerate instead): the 248 MB Stage IV checkpoint, the 180 individual
turntable PNGs, and the 14 GB of DreamBooth priors.

---

## `stage1-concept-generation/owl/`

The paper's **Stage I**, which milestone 1 skipped by using the concept images that ship with the
repo. Generates new concept images from the reference model's renderings via DreamBooth + text2img.
Run on 2026-11-29: 320 images in 29 min 42 s. Needed four fixes before it would run at all — see
[CS535_README.md](../CS535_README.md#stage-i-could-not-run-as-shipped).

| file | what it is |
|---|---|
| `checkpoint_progression.png` | 6 samples each from checkpoints 75 / 150 / 250 (top to bottom row) |
| `sample_ckpt75_*.png` | four full-resolution samples from checkpoint 75 |

`checkpoint_progression.png` is the one worth keeping: it shows DreamBooth overfitting across
training, and why **checkpoint 75 is the one to sample from**. Later checkpoints gain fidelity but
lose variety, and checkpoint 150 drifts into close-up crops that Wonder3D cannot use because it
needs a whole object in frame.

The other 316 images stay in `dreambooth/output/` (79 MB, gitignored).

---

## `milestone3-instantmesh/{owl_0,owl_1}/`

Milestone 3: **InstantMesh run standalone**, on the same concept images the Wonder3D baseline
used, before any integration into `run.py`. Run on 2026-11-30 with the `instant-mesh-large`
variant and `--save_video --export_texmap`.

Both images were produced in a single invocation (InstantMesh's `run.py` accepts a directory),
taking **69-71 s for the pair** with weights already cached (about 37 s each when run
separately), at a peak of **22,553 MiB of 24,463**.

That figure is from `nvidia-smi` on a post-reboot run with
[`scripts/instantmesh_vram_wrap.py`](../scripts/instantmesh_vram_wrap.py) reporting torch's own
counters in the same process: torch reserved 21,958 MiB, so the in-process number understates
whole-GPU use by 595 MiB (the CUDA context). It is directly comparable to the milestone-1
Wonder3D figures, which were also taken with `nvidia-smi`. Full notes in
[CS535_README.md](../CS535_README.md#milestone-3--instantmesh-standalone).

| file | what it is |
|---|---|
| `zero123plus_6views.png` | the six-view grid Zero123++ generates — InstantMesh's intermediate, analogous to Wonder3D's multi-view step |
| `turntable.mp4` | 120-frame turntable of the reconstructed mesh |
| `turntable_contact_sheet.png` | 8 frames of that turntable tiled 4×2, for a view at a glance |
| `texture_map.png` | the baked 1024×1024 UV texture that `--export_texmap` produces |

**The `.obj` meshes are deliberately not here**, matching the milestone-1 judgement call.
`owl_1.obj` is 5.6 MB and `owl_0.obj` is 4.6 MB. Both regenerate in a single 69 s invocation:

```bash
cd InstantMesh && CUDA_VISIBLE_DEVICES=0 \
  /home/aubuntu/miniforge3/envs/instantmesh/bin/python run.py \
  configs/instant-mesh-large.yaml ../data/concept_images/elevation_20 \
  --save_video --export_texmap
```

They land in `InstantMesh/outputs/instant-mesh-large/meshes/` (gitignored). Milestone 4 consumes
them from there, so there is no need to commit them.

**What the contact sheet shows.** The front is strong — the blue tunic, gold belt and yellow eyes
all survive into the mesh — and the silhouette is clean from every angle. The back is a smooth,
featureless brown surface, which is what single-image reconstruction gives you when the input
only shows the front. That asymmetry is the thing to watch in milestone 4: it is exactly the
deficit ThemeStation's Stage II is supposed to repair.

---

## `milestone4-instantmesh-coarse3d/`

Milestone 4: **InstantMesh wired in as a coarse-3D backend**, producing the instant-nsr-pl
checkpoint that Stage II consumes. Run on 2026-11-30 on `owl_1`, from the milestone-3 mesh
`InstantMesh/outputs/instant-mesh-large/meshes/owl_1.obj`. The fit itself
(`Wonder3D/instant-nsr-pl/launch.py`) is **unchanged** — only the views it is fed are new.

Fit wall time 4 min 52 s, whole script 328 s, final test PSNR 26.08, renders at 1024×1024 where
the Wonder3D baseline's were 256×256. Full notes, including why `shape_init` was rejected and the
VRAM caveats, in
[CS535_README.md](../CS535_README.md#milestone-4--instantmesh-as-a-coarse-3d-backend).

| file | what it is |
|---|---|
| `turntable_contact_sheet.png` | 8 frames of the coarse-3D turntable at 45° steps, tiled 4×2 — each panel is the RGB render beside its normal map, angle-labelled. **The one file to look at first.** |
| `turntable_coarse_instantmesh.mp4` | the full 180-frame turntable of the fitted coarse 3D, 30 fps, re-encoded from the PNGs |
| `nsr_test_views_instantmesh.mp4` | instant-nsr-pl's own 6-view test render at step 5000 — **the direct counterpart of milestone 1's `turntable_coarse_stage2.mp4`**, so the two backends' coarse 3D can be compared frame for frame |
| `ortho_views_instantmesh_rz-90.png` | the six orthographic views our renderer feeds the fit — **the chosen rotation sign.** `front` shows the owl's face, vest and belt, matching the concept image |
| `ortho_views_instantmesh_rz+90.png` | the same six views at the *rejected* sign: `front` shows the owl's back and `back` shows its face. Kept because the pair **is** the evidence for the sign — neither sheet means anything alone |
| `ortho_views_wonder3d_baseline.png` | the Wonder3D baseline's six diffusion views for the same asset, upscaled from 256×256. The comparison with the sheet above is the argument for this whole approach: the baseline's views disagree with each other about the owl's tilt and proportions, the rendered ones cannot |

**On the turntable files.** `outputs/coarse-3d-model-video/owl_1_instantmesh/save/it5000-test/`
holds 180 PNGs at 1024×512, 31 MB. None of them are committed: the `.mp4` is 412 KB for the same
content, and the contact sheet is what anyone will actually look at.

**There is no like-for-like Wonder3D turntable**, and that is worth stating plainly rather than
quietly substituting one. `outputs/coarse-3d-model-video/owl_1/` is **empty** — the milestone-1
baseline never had `scripts/run_coarse3d_video.sh` run against it. `nsr_test_views_instantmesh.mp4`
is the honest comparison instead: it is instant-nsr-pl's own 6-view test render, the exact
counterpart of the baseline's `turntable_coarse_stage2.mp4` in
[`milestone1-wonder3d-baseline/owl_1/`](milestone1-wonder3d-baseline/owl_1/), produced by the same
unchanged code at the same step. (Both are 6 frames at 4096×1024, not 180-frame turntables, in
spite of the baseline file's name.)

**The exported coarse mesh is deliberately not here**, matching the milestone-1 and milestone-3
judgement calls. `Wonder3D/instant-nsr-pl/exp/mesh-ortho-instantmesh-owl_1/save/it5000-mc192.obj`
is 13 MB (the baseline's equivalent is 12 MB), and both regenerate from their checkpoints. The
98 MB coarse-3D checkpoints themselves are not here either.

**What the contact sheet shows.** An upright, closed, correctly proportioned owl facing the camera
at 0°, with the blue tunic and gold belt intact and the normal maps smooth and consistent. The back
is a featureless brown dome — inherited faithfully from the InstantMesh mesh, which milestone 3
already recorded as having a blank back. That is the fit doing its job, not failing at it; the back
is what Stage II exists to repair.

**This is one asset.** It demonstrates that the mechanism works end to end through the coarse-3D
stage. It is not a quality comparison against Wonder3D — that needs the full pipeline and is
milestone 8.

---

## `milestone5-stage2-instantmesh/`

Milestone 5: **Stage II (Dual Score Distillation, 5000 steps) run to completion from the
InstantMesh-derived checkpoint.** Run on 2026-12-01 on `owl_1`; 1 h 56 min 48 s wall clock,
training 1:53:55 at 1.37 s/it, whole-GPU `nvidia-smi` sampler read **22,013 MiB (a lower bound,
not a peak)**. Full notes in
[CS535_README.md](../CS535_README.md#milestone-5--stage-ii-runs-from-an-instantmesh-derived-checkpoint).

**This is a hybrid run, not a backend comparison.** Only the coarse 3D is InstantMesh's; the
DreamBooth prior and the contextual-loss targets are still the Wonder3D baseline's. Do not read
the contact sheet as milestone 8.

**The finished asset is visibly worse than the baseline's**, and it degrades *during* training —
step 0 is clean, step 1000 already shows the damage, step 5000 has a collapsed face and scale-like
artifacts. An azimuth offset between the two assets was the suspected cause; it was measured on
2026-12-01 and **ruled out** — the relative offset is 5.6 deg (measured on the second of two coarse fits, not the one Stage IV trained from; see the provenance caveat in the README), and neither geometric dragging nor
loss of high-frequency detail explains the gap either. The supervision-mismatch explanation
that was left standing here was **tested in milestone 6 and refuted** (regenerating every prior
from InstantMesh moved the score +0.0008, 0.4 SE; see the milestone 6 entry below). See
[Next steps — the azimuth offset](../CS535_README.md#next-steps--the-azimuth-offset-investigated-2026-12-01-not-the-cause).

| file | what it is |
|---|---|
| `turntable_contact_sheet_instantmesh_vs_wonder3d_baseline.png` | camera indices 0, 30, 60, 90, 120, 150 from `it5000-test` of **both** runs, same indices for each, RGB beside normal map. **The one file to look at first.** |
| `turntable_final_instantmesh.mp4` | the full 180-view test turntable of this run, 30 fps, re-encoded from the PNGs |
| `mesh_renders_instantmesh_exported_4views.png` | the exported textured mesh (`it5000-export/model.obj`, 79,136 v / 158,268 f) rendered at azimuth 0, 90, 180, 270, tiled with labels. Recipe: `python scripts/render_exported_mesh.py outputs/instantmesh/owl_1/save/it5000-export/model.obj outputs/instantmesh/owl_1/save/it5000-export/texture_kd.jpg <prefix>` (writes `<prefix>_a..d.png`; the sheet is those four at 512 px with labels; inspection camera, not ThemeStation's) |
| `step0_validation_instantmesh_vs_wonder3d_baseline.png` | `it0-0.png` of each run, written before any optimisation step: this run's owl is fully formed and textured at step 0, direct evidence that both `model.geometry` and `model.texture` loaded from the checkpoint |
| `run_start_epoch_instantmesh_stage2_run.txt`, `run_start_iso_instantmesh_stage2_run.txt`, `run_end_epoch_instantmesh_stage2_run.txt`, `run_end_instantmesh_stage2_run.txt` | the run's start and end timestamps (epoch 1796146417 to 1796153425 = 7008 s; the end file records exit code 0). Archived here because the originals in gitignored `logs/milestone5-instantmesh/run-{start,end}.*` exist only on the machine that ran it |
| `vram_samples_instantmesh_stage2_run.txt` | raw `nvidia-smi` samples (1 header line + 710 at 10 s) for this run. The first ~2 minutes are idle: the sampler also covered a failed first launch |

**Not kept here:** the 248 MB Stage II checkpoint, the 180 individual PNGs, the 16 MB
`model.obj`, and the baseline's equivalents, all regenerable and all gitignored.

---

## `milestone6-instantmesh-priors/`

Milestone 6: **InstantMesh-derived DreamBooth priors, two view-resolution arms** (1024 px and 256 px),
each run through Stage III and Stage IV on `owl_1`, one seed. Pre-registered result (rule fixed
before any GPU run): arm-1024 is **no different from the milestone-5 hybrid** (+0.0008, 0.4 SE);
arm-256 **partially recovers** (+0.0162, real) but remains 6.4 SE below the Wonder3D baseline, so
63% of the original gap survives. Net Stage IV times: arm-1024 1 h 56 m 46 s, arm-256 1 h 52 m 28 s
(raw 11 h 41 m 59 s minus a 9 h 49 m 31 s deliberate pause). VRAM 21,979 / 21,987 MiB, lower bounds.
Full notes in
[CS535_README.md](../CS535_README.md#milestone-6--instantmesh-derived-dreambooth-priors-two-resolution-arms).
Regenerating the supervision did not fix the gap, which is why the milestone 5 entry above was
corrected in place.

**One asset, one seed, not milestone 8.**

| file | what it is |
|---|---|
| `contact_sheet_four_way_baseline_hybrid_arm1024_arm256.png` | camera indices 0, 30, 60, 90, 120, 150 of `it5000-test` for the Wonder3D baseline, milestone-5 hybrid, arm-1024 and arm-256, RGB panel, each row labelled with supervision provenance and view resolution. Same indices are the same camera but the assets sit at slightly different azimuths. **Look at this first.** |
| `turntable_final_instantmesh_priors_arm1024.mp4`, `turntable_final_instantmesh_priors_arm256.mp4` | full 180-view test turntable of each arm, 30 fps, re-encoded from the PNGs (two-panel RGB and normal) |
| `preregistration_milestone6.txt` | verbatim copy of `logs/milestone6/preregistration.txt`, the decision rule written before any milestone 6 GPU run. Archived here because `logs/` is gitignored |
| `vram_samples_arm1024_stage4.txt`, `vram_samples_arm256_stage4.txt` | raw `nvidia-smi` samples at 10 s. The arm-256 file has one deliberate 9 h 49 m gap (sampler suspended with the run) |
| `arm1024_*.epoch`, `arm1024_*.iso`, `arm256_*.epoch`, `arm256_*.iso` | preflight, Stage III and Stage IV start/end timestamps per arm. Stage IV arm-1024 1796179068 to 1796186074 = 7006 s; arm-256 1796186113 to 1796228232 = 42,119 s raw, 6748 s net |
| `arm256_PAUSED-at.iso`, `arm256_RESUMED-at.iso`, `arm256_PAUSE-NOTE.txt` | the arm-256 SIGSTOP pause (23:53:31 to 09:43:02) and its note. Subtract it before quoting any time |

| `arm1024_stage4-console_full.txt`, `arm256_stage4-console_full.txt` | the complete Stage IV console logs, unfiltered, for each arm: the only record of exit 0 and "`max_steps=5000` reached" (otherwise in gitignored `logs/`). Progress-bar lines are included; the arm-256 bar's s/it is poisoned by the pause |

**Not kept here:** checkpoints, the 180 individual PNGs per run, the `model.obj` exports, and the
DreamBooth priors, all regenerable and gitignored.

---

## `milestone8-comparison/`

Milestones 7-8: **the full pipeline on `owl_0` with both backends, and the two-asset comparison.** Run on 2026-12-02. InstantMesh end to end 2 h 19 m 14 s (1796243437 to 1796251791), Wonder3D baseline 2 h 18 m 47 s (1796253004 to 1796261331): 27 s apart. CLIP on `owl_0`: baseline 0.8262, InstantMesh 0.8185 (-0.0077, 95% CI [-0.0131, -0.0022], InstantMesh higher on 94/180 views). Full notes in
[docs/milestones/07-08-full-pipeline-and-comparison.md](../docs/milestones/07-08-full-pipeline-and-comparison.md).

**Two assets, one seed each, and the two were not produced the same way** (`owl_0` fresh end to end; `owl_1`'s best arm reused an older coarse fit). Scores are comparable only within one asset.

| file | what it is |
|---|---|
| `owl0_baseline_vs_instantmesh.png` | camera indices 0, 30, 60, 90, 120, 150 of `it5000-test`, RGB panel only, `owl_0` baseline above, `owl_0` InstantMesh below. **The headline figure.** |
| `owl1_four_way.png` | a byte-for-byte copy of `../milestone6-instantmesh-priors/contact_sheet_four_way_baseline_hybrid_arm1024_arm256.png` (baseline, hybrid, arm-1024, arm-256), kept here so the comparison is in one directory |
| `both_assets_summary.png` | camera 0 of `owl_0` baseline, `owl_0` InstantMesh, `owl_1` baseline, `owl_1` arm-256: the whole project's outcome in one image |
| `owl0_instantmesh_e2e_{start,end}.epoch`, `owl0_instantmesh_e2e_start.iso` | start and end timestamps of the InstantMesh run (from `logs/milestone7-owl0/`) |
| `owl0_baseline_{start,end}.epoch`, `owl0_baseline_start.iso` | the same for the Wonder3D baseline (from `logs/milestone8-owl0-baseline/`) |
| `owl0_instantmesh_e2e_console_tail.txt`, `owl0_baseline_console_tail.txt` | the last 40 non-progress-bar lines of each console log (the full logs are 3.4 MB each and stay in gitignored `logs/`). They show the export finishing; **neither records an exit code**, so the epochs are the completion evidence |
| `vram_samples_owl0_instantmesh_e2e.txt`, `vram_samples_owl0_baseline.txt` | raw `nvidia-smi` samples at 10 s; maximum 23,923 MiB in each, a lower bound. The InstantMesh file keeps sampling until 20:53, so it also covers the baseline run: use only samples from 15:30:37 to 17:49:51 |

**Not kept here:** checkpoints, the 180 PNGs per run, the exports, and the two full 3.4 MB console logs.

