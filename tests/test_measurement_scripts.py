"""Tests for scripts/measure_shape_drift.py and scripts/measure_render_detail.py."""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import measure_shape_drift as msd  # noqa: E402
import measure_render_detail as mrd  # noqa: E402


def _save(mesh, path):
    mesh.export(str(path))
    return str(path)


def _box(extents=(1, 2, 3)):
    return trimesh.creation.box(extents=extents)


def test_identical_meshes_score_zero(tmp_path):
    a = _save(_box(), tmp_path / "a.obj")
    assert msd.chamfer_files(a, a, points=2000, seeds=[0])["mean"] == pytest.approx(0, abs=1e-9)


def test_translation_is_removed_by_centring(tmp_path):
    m = trimesh.creation.icosphere()
    m2 = m.copy(); m2.apply_translation([5, -3, 2])
    a, b = _save(m, tmp_path / "a.obj"), _save(m2, tmp_path / "b.obj")
    assert msd.chamfer_files(a, b, points=5000, seeds=[0])["mean"] < 0.01


def test_scale_is_removed_by_normalisation(tmp_path):
    m = trimesh.creation.icosphere()
    m2 = m.copy(); m2.apply_scale(7.0)
    a, b = _save(m, tmp_path / "a.obj"), _save(m2, tmp_path / "b.obj")
    assert msd.chamfer_files(a, b, points=5000, seeds=[0])["mean"] < 0.01


def test_result_is_symmetric(tmp_path):
    a = _save(_box((1, 2, 3)), tmp_path / "a.obj")
    b = _save(trimesh.creation.icosphere(), tmp_path / "b.obj")
    ab = msd.chamfer_files(a, b, points=3000, seeds=[0])["mean"]
    ba = msd.chamfer_files(b, a, points=3000, seeds=[0])["mean"]
    assert ab == pytest.approx(ba, rel=1e-9)
    assert ab > 0.01


def test_seed_changes_result_within_tolerance(tmp_path):
    a = _save(_box((1, 2, 3)), tmp_path / "a.obj")
    b = _save(trimesh.creation.icosphere(), tmp_path / "b.obj")
    r = msd.chamfer_files(a, b, points=20000, seeds=[0, 1, 2])
    v = r["per_seed"]
    assert len(set(v)) > 1
    assert max(v) - min(v) < 0.05 * np.mean(v)
    assert r["params"]["points"] == 20000 and r["params"]["seeds"] == [0, 1, 2]


def _panels(left, right):
    return np.concatenate([left, right], axis=1).astype(np.uint8)


def _write(arr, path):
    Image.fromarray(arr).save(path)
    return str(path)


def test_uniform_image_has_zero_detail(tmp_path):
    left = np.full((64, 64, 3), 128, np.uint8)
    p = _write(_panels(left, np.zeros_like(left)), tmp_path / "u.png")
    assert mrd.measure(p)["laplacian_variance"] == pytest.approx(0)


def test_noise_scores_higher_than_smooth_gradient(tmp_path):
    rng = np.random.default_rng(0)
    grad = np.tile(np.linspace(50, 200, 64)[None, :, None], (64, 1, 3)).astype(np.uint8)
    noise = rng.integers(50, 200, (64, 64, 3)).astype(np.uint8)
    z = np.zeros_like(grad)
    g = mrd.measure(_write(_panels(grad, z), tmp_path / "g.png"))["laplacian_variance"]
    n = mrd.measure(_write(_panels(noise, z), tmp_path / "n.png"))["laplacian_variance"]
    assert n > 100 * max(g, 1e-6)


def test_mask_excludes_white_background(tmp_path):
    rng = np.random.default_rng(1)
    left = np.full((64, 64, 3), 255, np.uint8)
    left[16:48, 16:48] = rng.integers(50, 200, (32, 32, 3))
    r = mrd.measure(_write(_panels(left, np.zeros_like(left)), tmp_path / "m.png"))
    assert 0.2 < r["mask_fraction"] < 0.3
    # variance is computed over mask only, so adding more white must not dilute it
    big = np.full((128, 128, 3), 255, np.uint8)
    big[48:80, 48:80] = left[16:48, 16:48]
    r2 = mrd.measure(_write(_panels(big, np.zeros_like(big)), tmp_path / "m2.png"))
    assert r2["laplacian_variance"] == pytest.approx(r["laplacian_variance"], rel=0.05)


def test_left_panel_only_is_measured(tmp_path):
    rng = np.random.default_rng(2)
    left = np.full((64, 64, 3), 128, np.uint8)
    noisy_right = rng.integers(0, 255, (64, 64, 3)).astype(np.uint8)
    r = mrd.measure(_write(_panels(left, noisy_right), tmp_path / "l.png"))
    assert r["laplacian_variance"] == pytest.approx(0)
    assert r["params"]["panel"] == "left"


def test_unit_extent_option_halves_default(tmp_path):
    a = _save(_box((1, 2, 3)), tmp_path / "a.obj")
    b = _save(trimesh.creation.icosphere(), tmp_path / "b.obj")
    d = msd.chamfer_files(a, b, points=3000, seeds=[0])
    u = msd.chamfer_files(a, b, points=3000, seeds=[0], mode="unit-extent")
    assert d["mean"] == pytest.approx(2 * u["mean"], rel=1e-9)
    assert "half-extent" in d["params"]["normalisation"]


# ---- pinned-value and mutation-resistance tests ----

class _Stub:
    def __init__(self, pts):
        self.pts = np.asarray(pts, dtype=float)


def _fixed_sampler(monkeypatch):
    monkeypatch.setattr(trimesh.sample, "sample_surface",
                        lambda mesh, n, seed=None: (mesh.pts, None))


def test_absolute_chamfer_value_is_pinned(monkeypatch):
    # A = {(-2,0,0),(2,0,0)}; B = {(-1,-1,0),(1,1,0)}. Both are already centred.
    # half-extent: A/2 -> (+-1,0,0); B/1 -> unchanged.
    #   A->B: (-1,0,0)->(-1,-1,0)=1 ; (1,0,0)->(1,1,0)=1 ; mean 1
    #   B->A: (-1,-1,0)->(-1,0,0)=1 ; (1,1,0)->(1,0,0)=1 ; mean 1
    #   Chamfer = 0.5*(1+1) = 1.0   (a sum instead of a mean would give 2.0)
    # unit-extent: A/4 -> (+-0.5,0,0); B/2 -> (+-0.5,+-0.5,0): all NN distances 0.5.
    _fixed_sampler(monkeypatch)
    a = _Stub([[-2, 0, 0], [2, 0, 0]])
    b = _Stub([[-1, -1, 0], [1, 1, 0]])
    assert msd.chamfer_meshes(a, b, 2, [0])[0] == pytest.approx(1.0, abs=1e-12)
    assert msd.chamfer_meshes(a, b, 2, [0], "unit-extent")[0] == pytest.approx(0.5, abs=1e-12)


def test_normalisation_follows_sampled_points_not_vertices():
    # Box plus one unreferenced far vertex: vertex extent is ~100, sampled extent ~1.
    box = _box((1, 1, 1))
    verts = np.vstack([box.vertices, [[100.0, 0, 0]]])
    m = trimesh.Trimesh(vertices=verts, faces=box.faces, process=False)
    pts = msd.sample_normalised(m, 5000, seed=0)
    assert np.abs(pts).max() == pytest.approx(1.0)
    assert (pts.min(0) + pts.max(0)) / 2 == pytest.approx(np.zeros(3), abs=1e-9)
    # and the result against the plain box stays small (a vertex-bound bug gives ~0.5)
    r = msd.chamfer_meshes(m, box, 5000, [0])[0]
    assert r < 0.05


def test_printed_params_record_seeding_and_versions(tmp_path):
    a = _save(_box(), tmp_path / "a.obj")
    p = msd.chamfer_files(a, a, points=100, seeds=[0])["params"]
    assert "same seed" in p["seeding"]
    assert set(p["versions"]) == {"trimesh", "numpy", "scipy"}


def _left_only(left, tmp_path, name):
    left = np.asarray(left, np.uint8)
    return _write(_panels(left, np.zeros_like(left)), tmp_path / name)


def test_threshold_boundary_is_pinned(tmp_path):
    # 4 px at grey 244 (in), 4 px at 245 (out: strict <), 4 px at 250 (out), rest 255.
    left = np.full((8, 8, 3), 255, np.uint8)
    left[0, :4] = 244; left[2, :4] = 245; left[4, :4] = 250
    assert mrd.measure(_left_only(left, tmp_path, "t.png"))["mask_pixels"] == 4


def test_grey_is_mean_of_rgb_for_mask(tmp_path):
    # (255,255,200): mean 236.7 -> inside the mask; G-channel grey (255) would exclude it.
    left = np.full((8, 8, 3), 255, np.uint8)
    left[:2, :2] = (255, 255, 200)
    assert mrd.measure(_left_only(left, tmp_path, "g.png"))["mask_pixels"] == 4


def test_laplacian_value_is_pinned_hand_computed(tmp_path):
    # 5x5 field of grey 100 with centre (255,45,45): mean-RGB grey 115 (G channel would be 45).
    # 4-neighbour Laplacian: centre = 4*100 - 4*115 = -60; the 4 adjacent pixels = 115+300-400 = +15;
    # all other pixels 0 (reflect border). Mean = (-60+4*15)/25 = 0.
    # Variance = (60^2 + 4*15^2)/25 = (3600+900)/25 = 180.
    # An 8-neighbour kernel or G-channel grey gives a different value.
    left = np.full((5, 5, 3), 100, np.uint8)
    left[2, 2] = (255, 45, 45)
    r = mrd.measure(_left_only(left, tmp_path, "l.png"))
    assert r["mask_pixels"] == 25
    assert r["laplacian_variance"] == pytest.approx(180.0, rel=1e-9)
