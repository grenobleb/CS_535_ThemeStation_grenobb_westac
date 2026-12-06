> Follow-up investigation (2026-12-01) of whether an azimuth offset explains the quality gap: it does not. Back to the [project README](../../CS535_README.md).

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
each asset's orientation directly ([`scripts/measure_azimuth_offset.py`](../../scripts/measure_azimuth_offset.py)):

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

The Wonder3D step-5000 value is 3464.3, i.e. 3464 (an earlier draft rounded it up). That one render is threshold-sensitive: 3907 / 3464 / 3325 at background thresholds 200 / 245 / 254 (about +-8%), so single-digit differences in this measure are not real. The roughly 2x ratio between the two runs survives any reasonable threshold.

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
   [Milestone 6](06-instantmesh-priors.md#milestone-6--instantmesh-derived-dreambooth-priors-two-resolution-arms).
2. **Reconsider Option C from the milestone 4 design**, which was deferred to "after milestone 7":
   write the SDF and colour MLP directly from the mesh instead of refitting through renders.
   Measurement 3 gives it a concrete motive it did not have before — if the refit is what loses
   InstantMesh's texture quality, Option B's round trip is the bottleneck and no amount of
   DSD tuning will recover it.

*(Written before milestone 6.)* Step 1 has since been done and did not remove the gap, so the
render-and-refit round trip (item 2) is now the lead explanation for what remains.

---

