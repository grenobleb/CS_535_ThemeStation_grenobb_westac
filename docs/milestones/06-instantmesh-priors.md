> Milestone 6: DreamBooth priors regenerated from InstantMesh in two view-resolution arms (1024 px and 256 px), pre-registered CLIP comparison. Back to the [project README](../../CS535_README.md).

## Milestone 6 — InstantMesh-derived DreamBooth priors, two resolution arms

> Run dates: **2026-12-01 to 2026-12-02**. Test case `owl_1`, one seed. Artifacts in
> [results/milestone6-instantmesh-priors/](../../results/milestone6-instantmesh-priors/).

### The pre-registered verdict (stated before any discussion of the figures)

The decision rule was written to [`logs/milestone6/preregistration.txt`](../../results/milestone6-instantmesh-priors/preregistration_milestone6.txt)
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

[`contact_sheet_four_way_baseline_hybrid_arm1024_arm256.png`](../../results/milestone6-instantmesh-priors/contact_sheet_four_way_baseline_hybrid_arm1024_arm256.png):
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
[`arm256_PAUSE-NOTE.txt`](../../results/milestone6-instantmesh-priors/arm256_PAUSE-NOTE.txt).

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

