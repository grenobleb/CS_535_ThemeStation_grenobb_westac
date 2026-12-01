"""Prove the InstantMesh coarse checkpoint would populate the DSD stage's network.

threestudio/systems/base.py loads the coarse checkpoint with
`prev_geometry.load_state_dict(state_dict, strict=False)`. With strict=False a
state dict whose keys do not match loads without raising and leaves the network at
its random init, so "the pipeline ran" is not evidence the checkpoint was accepted.
These tests close that hole by exercising the real loader.
"""
import os
import subprocess
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.join(REPO_ROOT, "Wonder3D", "instant-nsr-pl", "exp")
# Non-"-v1" names on purpose: a stale epoch=0-step=5000-v1.ckpt sits beside the real one.
INSTANTMESH_CKPT = os.path.join(EXP_DIR, "mesh-ortho-instantmesh-owl_1", "ckpts",
                                "epoch=0-step=5000.ckpt")
BASELINE_CKPT = os.path.join(EXP_DIR, "mesh-ortho-owl_1", "ckpts",
                             "epoch=0-step=5000.ckpt")

# threestudio.utils.misc imports tinycudann, which raises OSError without a CUDA device,
# even though the loading below uses map_location="cpu".
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(),
                               reason="threestudio.utils.misc imports tinycudann, which needs CUDA")
# exp/ is git-ignored, so the checkpoints are absent on a fresh clone: skip, not error.
needs_instantmesh_ckpt = pytest.mark.skipif(
    not os.path.exists(INSTANTMESH_CKPT),
    reason=f"InstantMesh checkpoint not present: {INSTANTMESH_CKPT}")
needs_baseline_ckpt = pytest.mark.skipif(
    not os.path.exists(BASELINE_CKPT),
    reason=f"baseline checkpoint not present: {BASELINE_CKPT}")

pytestmark = [needs_gpu, needs_instantmesh_ckpt, needs_baseline_ckpt]


_LOADER_SNIPPET = """
import sys, torch
from threestudio.utils.misc import load_module_weights
out_path, *ckpts = sys.argv[1:]
res = {}
for ckpt in ckpts:
    for module_name in ("model.geometry", "model.texture"):
        res[(ckpt, module_name)] = load_module_weights(
            ckpt, module_name=module_name, map_location="cpu")
torch.save(res, out_path)
"""


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    """Run the real load_module_weights in a fresh interpreter and return its results.

    A subprocess on purpose: importing threestudio.utils.misc registers the OmegaConf
    resolver 'calc_exp_lr_decay_rate', which instant-nsr-pl's utils.misc (imported by
    tests/test_instantmesh_ortho.py) also registers, so whichever is imported second
    in one process raises. Isolating the import keeps both test files order-independent.
    """
    out = str(tmp_path_factory.mktemp("stage2") / "weights.pt")
    subprocess.run([sys.executable, "-c", _LOADER_SNIPPET, out, INSTANTMESH_CKPT, BASELINE_CKPT],
                   cwd=REPO_ROOT, check=True, timeout=900)
    return torch.load(out, map_location="cpu", weights_only=False)


def _load(loaded, path, module_name):
    return loaded[(path, module_name)]


def test_geometry_weights_are_not_empty_under_the_hardcoded_prefix(loaded):
    """base.py loads module_name='model.geometry' and then load_state_dict(strict=False).
    An empty dict would leave the SDF at its random init with no error raised."""
    state_dict, _, _ = _load(loaded, INSTANTMESH_CKPT, "model.geometry")
    assert len(state_dict) == 7


def test_material_weights_are_not_empty_under_the_hardcoded_prefix(loaded):
    state_dict, _, _ = _load(loaded, INSTANTMESH_CKPT, "model.texture")
    assert len(state_dict) == 6


def test_geometry_state_dict_is_strictly_compatible_with_the_baselines(loaded):
    """Same keys, same shapes -- which is the only thing that makes strict=False safe."""
    ours, _, _ = _load(loaded, INSTANTMESH_CKPT, "model.geometry")
    base, _, _ = _load(loaded, BASELINE_CKPT, "model.geometry")
    assert set(ours) == set(base)
    assert {k: v.shape for k, v in ours.items()} == {k: v.shape for k, v in base.items()}


def test_texture_keys_match_the_baselines(loaded):
    """base.py restores colour from the model.texture prefix via material_convert_from,
    so the baked texture only survives if the keys line up under strict=False."""
    ours, _, _ = _load(loaded, INSTANTMESH_CKPT, "model.texture")
    base, _, _ = _load(loaded, BASELINE_CKPT, "model.texture")
    assert set(ours) == set(base)


def test_texture_shapes_match_the_baselines(loaded):
    ours, _, _ = _load(loaded, INSTANTMESH_CKPT, "model.texture")
    base, _, _ = _load(loaded, BASELINE_CKPT, "model.texture")
    assert {k: v.shape for k, v in ours.items()} == {k: v.shape for k, v in base.items()}


def test_weights_actually_differ_from_the_baseline(loaded):
    """Identical weights would mean the wrong file was fitted or copied."""
    ours, _, _ = _load(loaded, INSTANTMESH_CKPT, "model.geometry")
    base, _, _ = _load(loaded, BASELINE_CKPT, "model.geometry")
    assert any(not torch.equal(ours[k], base[k]) for k in ours)


def test_epoch_is_0(loaded):
    _, epoch, _ = _load(loaded, INSTANTMESH_CKPT, "model.geometry")
    assert epoch == 0


def test_global_step_is_5000_so_global_step_offset_lines_up(loaded):
    """configs/theme-station-optimization.yaml sets global_step_offset: 5000."""
    _, _, global_step = _load(loaded, INSTANTMESH_CKPT, "model.geometry")
    assert global_step == 5000
