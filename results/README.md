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
