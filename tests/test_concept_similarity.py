"""Tests for scripts/measure_concept_similarity.py (the pre-registered quality metric)."""
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import measure_concept_similarity as mcs  # noqa: E402


def _object(path, kind="owl"):
    im = Image.new("RGB", (128, 128), "white")
    d = ImageDraw.Draw(im)
    if kind == "owl":
        d.ellipse((30, 20, 98, 110), fill=(140, 90, 40))
        d.ellipse((45, 40, 60, 55), fill="yellow")
        d.ellipse((70, 40, 85, 55), fill="yellow")
    else:
        for i in range(0, 128, 8):
            d.rectangle((i, 0, i + 3, 128), fill=(0, 0, 255) if i % 16 else (255, 0, 0))
    im.save(path)


def _two_panel(path, kind="owl"):
    """RGB panel on white (left) + a normal-map-like black panel (right)."""
    _object(path, kind)
    left = Image.open(path)
    out = Image.new("RGB", (256, 128), "black")
    out.paste(left, (0, 0))
    ImageDraw.Draw(out).ellipse((150, 20, 230, 110), fill=(128, 128, 255))
    out.save(path)


def test_identical_image_scores_near_one(tmp_path):
    _object(tmp_path / "c.png")
    d = tmp_path / "r"
    d.mkdir()
    for i in range(3):
        _two_panel(d / f"{i}.png")
    r = mcs.score(tmp_path / "c.png", d)
    assert r["mean"] > 0.97 and r["mean"] <= 1.0
    assert len(r["per_view"]) == 3


def test_unrelated_image_scores_lower_than_identical(tmp_path):
    _object(tmp_path / "c.png")
    same, other = tmp_path / "same", tmp_path / "other"
    same.mkdir(), other.mkdir()
    _two_panel(same / "0.png")
    _two_panel(other / "0.png", kind="stripes")
    assert mcs.score(tmp_path / "c.png", other)["mean"] < mcs.score(tmp_path / "c.png", same)["mean"] - 0.1


def test_only_left_panel_is_used(tmp_path):
    _object(tmp_path / "c.png")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _two_panel(a / "0.png")
    im = Image.open(a / "0.png").copy()
    ImageDraw.Draw(im).rectangle((128, 0, 256, 128), fill=(255, 0, 0))  # wreck right panel
    im.save(b / "0.png")
    assert mcs.score(tmp_path / "c.png", a)["mean"] == pytest.approx(mcs.score(tmp_path / "c.png", b)["mean"], abs=1e-6)


def test_score_is_deterministic_across_runs(tmp_path):
    _object(tmp_path / "c.png")
    d = tmp_path / "r"
    d.mkdir()
    _two_panel(d / "0.png", "stripes")
    assert mcs.score(tmp_path / "c.png", d)["per_view"] == mcs.score(tmp_path / "c.png", d)["per_view"]


def test_missing_render_directory_errors_clearly(tmp_path):
    _object(tmp_path / "c.png")
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "measure_concept_similarity.py"),
         "--concept", str(tmp_path / "c.png"), "--renders", str(tmp_path / "nope")],
        capture_output=True, text=True)
    assert p.returncode != 0
    assert "nope" in p.stderr and "Traceback" not in p.stderr


def test_reports_the_model_identifier(tmp_path):
    _object(tmp_path / "c.png")
    d = tmp_path / "r"
    d.mkdir()
    _two_panel(d / "0.png")
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "measure_concept_similarity.py"),
         "--concept", str(tmp_path / "c.png"), "--renders", str(d)],
        capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "openai/clip-vit-base-patch32" in p.stdout
    assert mcs.MODEL_ID in p.stdout and mcs.MODEL_REVISION in p.stdout


def test_views_subsample_is_evenly_spaced_and_numeric_order(tmp_path):
    _object(tmp_path / "c.png")
    d = tmp_path / "r"
    d.mkdir()
    for i in (0, 2, 10, 1):
        _two_panel(d / f"{i}.png")
    r = mcs.score(tmp_path / "c.png", d, views=2)
    assert r["files"] == ["0.png", "10.png"]


def test_half_transparent_concept_is_composited_on_white():
    # pins white-vs-black compositing AND skipping alpha (RGB under alpha is non-white)
    im = Image.new("RGBA", (2, 1))
    im.putpixel((0, 0), (200, 0, 0, 128))   # half-transparent red, over white
    im.putpixel((1, 0), (10, 20, 30, 0))    # fully transparent, non-white RGB underneath
    out = mcs._on_white(im)
    assert out.mode == "RGB"
    assert out.getpixel((1, 0)) == (255, 255, 255)
    r, g, b = out.getpixel((0, 0))
    assert abs(r - 227) <= 1 and abs(g - 127) <= 1 and abs(b - 127) <= 1


def test_score_uses_composited_concept_end_to_end(tmp_path):
    # same RGB, different alpha-hidden content must give the same score as explicit white
    _object(tmp_path / "o.png")
    obj = Image.open(tmp_path / "o.png").convert("RGBA")
    obj.putpixel((0, 0), (0, 0, 0, 0))
    obj.save(tmp_path / "rgba.png")
    d = tmp_path / "r"
    d.mkdir()
    _two_panel(d / "0.png")
    assert mcs.score(tmp_path / "rgba.png", d)["mean"] == pytest.approx(
        mcs.score(tmp_path / "o.png", d)["mean"], abs=1e-6)


def test_negative_cosine_is_clamped_to_zero(tmp_path, monkeypatch):
    import numpy as np
    _object(tmp_path / "c.png")
    d = tmp_path / "r"
    d.mkdir()
    _two_panel(d / "0.png")
    monkeypatch.setattr(mcs, "_embed", lambda imgs: np.array([[1.0, 0.0], [-1.0, 0.0]]))
    assert mcs.score(tmp_path / "c.png", d)["per_view"] == [0.0]


def test_default_scores_every_view_and_reports_count(tmp_path):
    _object(tmp_path / "c.png")
    d = tmp_path / "r"
    d.mkdir()
    for i in range(25):
        _two_panel(d / f"{i}.png")
    assert len(mcs.score(tmp_path / "c.png", d)["per_view"]) == 25
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "measure_concept_similarity.py"),
         "--concept", str(tmp_path / "c.png"), "--renders", str(d)],
        capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "views_scored=25" in p.stdout
