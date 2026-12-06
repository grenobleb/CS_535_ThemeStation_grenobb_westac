> Milestones 7 and 8: one-command end-to-end run with the InstantMesh backend on `owl_0`, a matched Wonder3D baseline on `owl_0`, and the two-asset comparison. Back to the [project README](../../CS535_README.md).

## Milestones 7 and 8 — full pipeline on `owl_0`, and the comparison

> Run date: **2026-12-02**. Test cases `owl_0` (new) and `owl_1` (milestone 6), one seed each. Artifacts in
> [results/milestone8-comparison/](../../results/milestone8-comparison/).

### The findings, stated plainly

1. **The quality deficit is asset-dependent, not a property of the backend.** On `owl_0` the InstantMesh gap is -0.0077 (weak evidence: InstantMesh scores higher on 94/180 views). On `owl_1` it is -0.0274 (6.4 SE, clearly visible). The conclusion drawn from `owl_1` alone does not generalise.
2. **Supervision provenance alone changed nothing; view resolution did.** Regenerating every prior from InstantMesh at 1024 px moved `owl_1` by +0.0008 (0.4 SE, nothing). Matching view resolution to the baseline's 256 px moved it +0.0162 (6.4 SE), backwards from the obvious expectation: the *lower*-resolution arm wins. **Hypothesis, not finding:** `train_dreambooth.py` does `Resize(512)` + `RandomCrop(512)`, so 256 px views are upscaled exactly as the baseline's were, while 1024 px views are downscaled. No run varied the resize.
3. **There is no end-to-end runtime advantage.** The two full runs finished 27 seconds apart over 2 h 19 m. The backends share everything after view generation. Do not quote the coarse-stage saving in isolation.

### Two honesty requirements

- **The two assets were not produced the same way.** `owl_0` had a fresh end-to-end run with the best-known configuration (256 px views, InstantMesh priors from the start). `owl_1`'s best arm reused a 30 November coarse fit with priors retrofitted. Some of `owl_0`'s advantage may come from the pipeline being run properly rather than from the asset. **Within `owl_0` the comparison is matched** (same concept image, cameras, seed and step count; only the backend differs), which is what makes -0.0077 meaningful. Across assets it is not matched.
- **n = 2 assets, one seed each.** Every generalisation here carries that limit.

The metric (mean CLIP image-image cosine similarity of the 180 RGB test renders against the concept image, `scripts/measure_concept_similarity.py`, as in [milestone 6](06-instantmesh-priors.md)) measures **concept fidelity over a fixed camera set**, not 3D quality in the abstract. Scores are comparable only **within one asset's camera set**: `owl_0`'s 0.82 and `owl_1`'s 0.79 are different concept images and must not be compared to each other.

### Milestone 7: one command, end to end

`owl_0` was run through the whole pipeline with `run.py --coarse_3d_backend instantmesh` and 256 px views, one invocation. Two earlier launches failed before the real run and are kept as evidence in `logs/milestone7-owl0/` (gitignored): `attempt1-nerfacc-failed.txt` and `attempt2-expdir-guard.txt`. After those two failures the next launch ran clean: start 1796243437, end 1796251791 (**8354 s = 2 h 19 m 14 s**), final export written, 180 test renders. The console tail records the export finishing; the exit status itself is not in the console, so the start/end epochs are the evidence.

### Milestone 8: the `owl_0` baseline

The unmodified Wonder3D pipeline on `owl_0`, same seed and settings: start 1796253004, end 1796261331 (**8327 s = 2 h 18 m 47 s**), 180 test renders.

### Results

```
means:  owl_0  baseline 0.8262   InstantMesh e2e 0.8185
        owl_1  baseline 0.7963   m5-hybrid 0.7527   arm-1024 0.7535   arm-256 0.7689

owl_0  InstantMesh - baseline      -0.0077  SEM 0.0028  95%CI [-0.0131,-0.0022]  -2.8 SE  higher on  94/180
owl_1  arm-256     - baseline      -0.0274  SEM 0.0043  95%CI [-0.0358,-0.0190]  -6.4 SE  higher on  61/180
owl_1  arm-256     - m5-hybrid     +0.0162                                          +6.4 SE
owl_1  arm-1024    - m5-hybrid     +0.0008                                          +0.4 SE
```

All runs use `n_test_views 180`, `input_image_elevation_offset 20`, `eval_camera_distance 1.5`, `eval_fovy_deg 70.0`, so index N is the same camera in every run (it is not the same view of the owl: assets sit at different azimuths). The pairing is by camera index.

Reading the numbers: the `owl_0` CI excludes zero, but 94/180 wins is nearly a coin flip, so the evidence is weak and the effect is small. **The figures also show something the score does not:** the `owl_0` InstantMesh owl is slimmer, taller and longer-legged than the baseline's chunkier one, with comparable surface detail. The metric is small on this, and it is a visible difference in proportions, so "indistinguishable" would overstate it; "no visible loss of detail" is what the renders support.

### Runtime, full pipeline on `owl_0`

| | Wonder3D | InstantMesh |
|---|---|---|
| view generation | 67 s diffusion | ~35 s mesh + ortho render |
| NeuS fit, DreamBooth, DSD (Stages II-IV) | identical code | identical code |
| **whole pipeline** | **2 h 18 m 47 s** (8327 s) | **2 h 19 m 14 s** (8354 s) |

The InstantMesh run is **27 s slower** end to end. The backends differ only in view generation, which is under two minutes of a 2 h 19 m run. There is no runtime advantage.

VRAM: whole-GPU `nvidia-smi` samples at 10 s read a maximum of **23,923 MiB** for each run (InstantMesh at 15:45:00, inside its run window; baseline at 18:26:07). Both are lower bounds that include the CUDA context. `vram_samples_owl0_instantmesh_e2e.txt` is the raw sampler file and keeps running until 20:53, so it also covers the baseline run and the gap before it; use only samples inside 15:30:37-17:49:51 for the InstantMesh run.

### Figures

- [`owl0_baseline_vs_instantmesh.png`](../../results/milestone8-comparison/owl0_baseline_vs_instantmesh.png): cameras 0, 30, 60, 90, 120, 150, RGB panel only, baseline above, InstantMesh below.
- [`owl1_four_way.png`](../../results/milestone8-comparison/owl1_four_way.png): a copy of milestone 6's four-way sheet (baseline, hybrid, arm-1024, arm-256).
- [`both_assets_summary.png`](../../results/milestone8-comparison/both_assets_summary.png): camera 0 of all four finals.

### What this does not do

It does not show InstantMesh is as good as Wonder3D in general: that needs more assets and seeds. It does not isolate pipeline-run-properly from asset effects (the two assets were produced differently). It does not test the `Resize(512)` hypothesis. It does not compare scores across assets.

### Reproducing the scores

```bash
python scripts/measure_concept_similarity.py --concept data/concept_images/elevation_20/owl_0.png \
  --renders outputs/instantmesh-e2e/instantmesh256_owl_0/save/it5000-test
```
(and the same with `outputs/demo/owl_0/...`), then pair by camera index.
