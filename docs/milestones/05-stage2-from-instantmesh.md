> Milestone 5: Stage II run to completion from an InstantMesh-derived checkpoint (hybrid supervision), including the `strict=False` guard test. Back to the [project README](../../CS535_README.md).

## Milestone 5 — Stage II runs from an InstantMesh-derived checkpoint

> Run date: **2026-12-01**. Test case `owl_1`, from the milestone-4 checkpoint
> `Wonder3D/instant-nsr-pl/exp/mesh-ortho-instantmesh-owl_1/ckpts/epoch=0-step=5000.ckpt`.
> Artifacts in [results/milestone5-stage2-instantmesh/](../../results/milestone5-stage2-instantmesh/).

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
was milestone 6 (done: it moved the CLIP score by +0.0008, 0.4 SE, CI spanning zero, so supervision provenance is *not* the explanation for the quality gap; see [Milestone 6](06-instantmesh-priors.md#milestone-6--instantmesh-derived-dreambooth-priors-two-resolution-arms)), and the comparison itself is milestone 8.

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
[`step0_validation_instantmesh_vs_wonder3d_baseline.png`](../../results/milestone5-stage2-instantmesh/step0_validation_instantmesh_vs_wonder3d_baseline.png)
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
([`scripts/sample_gpu_memory.py`](../../scripts/sample_gpu_memory.py), 10 s interval) reported
**22,013 MiB** (710 samples, max gap 13 s, 0 poll failures, coverage 99.6%).
This is a **lower bound**: polling misses short-lived maxima between samples, and the figure is
whole-GPU so it also includes the CUDA context and any other process. Both biases act at once.
The pre-flight run read 21,393 MiB. Do not compare it to a torch-counter figure; milestone 4
already showed `nvidia-smi` reading *below* torch's own reserved counter. The sampler started
about two minutes before the real run (it spanned a failed first launch), so its span
(12:31:56 to 14:30:37) is longer than the 7008 s run; that cannot affect a maximum. Raw samples:
[`vram_samples_instantmesh_stage2_run.txt`](../../results/milestone5-stage2-instantmesh/vram_samples_instantmesh_stage2_run.txt)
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
   [`run.py:347`](../../run.py#L347) opens `{log_root}/{prior_key}.txt` with mode `"w"`. With the
   default `./logs` that is `logs/owl_1.txt`. The baseline's later `--export_mesh` invocation
   **already overwrote** its Nov 29 training log this way: `logs/owl_1.txt` (47,560 B) now holds
   only the export run and the training evidence is gone. This run escaped because training and
   export ran in one invocation (`--get_optim_3d --export_mesh`) and it used a separate
   `--log_root`, writing `logs/milestone5-instantmesh/owl_1.txt`. Always pass a fresh `--log_root`
   per invocation, including export-only reruns.
2. **The concept-image directory must be `elevation_20` and `CUDA_VISIBLE_DEVICES` must be
   exported.** `run.py` overrides `--input_image_elevation_offset` from the directory name
   whenever its last underscore-separated token is numeric (`run.py:659-660`), so `elevation_0` with an explicit
   `20` silently gets 0. `run.py:656` also calls `os.environ.get("CUDA_VISIBLE_DEVICES").split(",")`
   unguarded: the first launch of this run died instantly with `AttributeError: 'NoneType' object
   has no attribute 'split'` (log kept as `logs/milestone5-instantmesh/run-attempt1-failed.txt`),
   and `--gpu_ids` is an *index into* that variable, not a physical GPU id.
3. **`--run_batch` injects `--remove_dreambooth_ckpt`** into every child
   ([`run.py:562`](../../run.py#L562)), which deletes the DreamBooth checkpoints after inference
   ([`run.py:471-476`](../../run.py#L471)). Those are the baseline's priors and this run needs them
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
training is recorded in [Next steps](azimuth-investigation.md#next-steps--the-azimuth-offset-investigated-2026-12-01-not-the-cause). That is an observation
about this run's own trajectory, not a verdict on either backend. It leaves two things in
place for the owner to dispose of; nothing here deletes them. If wanted:

```bash
rm -r outputs/m5-preflight   # 558 MB, pre-flight scratch from this milestone
rm Wonder3D/instant-nsr-pl/exp/mesh-ortho-instantmesh-owl_1/ckpts/epoch=0-step=5000-v1.ckpt   # 102,763,817 B (98 MiB), stale, Nov 30 21:30, from milestone 4 and not read by anything
```

---

