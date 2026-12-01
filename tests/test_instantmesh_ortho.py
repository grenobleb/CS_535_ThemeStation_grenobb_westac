import os
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image
from scripts.instantmesh_ortho_views import (
    canonicalize_vertices, load_front_rotation, encode_normals, VIEW_NAMES,
    render_ortho_views, verify_view_dir, expected_height_fraction, _load_appearance)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Relative on purpose: these tests must be run from the repo root (see the README).
FIXED_POSES = "Wonder3D/instant-nsr-pl/datasets/fixed_poses"
OWL_OBJ = os.path.join(REPO_ROOT, "InstantMesh", "outputs", "instant-mesh-large",
                       "meshes", "owl_1.obj")
COARSE3D_SH = os.path.join(REPO_ROOT, "scripts", "run_coarse3d_instantmesh.sh")

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="nvdiffrast needs CUDA")
# InstantMesh/ is git-ignored, so the owl mesh is absent on a fresh clone: skip, not error.
needs_owl = pytest.mark.skipif(not os.path.exists(OWL_OBJ),
                               reason=f"InstantMesh mesh not present: {OWL_OBJ}")


def decode_world_normals(path):
    """Decode a written normals PNG with datasets/ortho.py's own functions.

    Returns (world_normals, mask) exactly as load_a_prediction would derive them,
    so a test asserting on the result is asserting on what the fit actually sees.
    """
    import sys
    sys.path.insert(0, os.path.join(REPO_ROOT, "Wonder3D", "instant-nsr-pl"))
    from datasets.ortho import (
        img2normal, normal_opengl2opencv, camNormal2worldNormal, inv_RT, RT_opengl2opencv)

    png = np.array(Image.open(path)).astype(np.float64)
    mask = png[..., 3] > 0.5 * 255
    rt_front_cv = RT_opengl2opencv(np.loadtxt(f"{FIXED_POSES}/000_front_RT.txt"))
    world = camNormal2worldNormal(
        inv_RT(rt_front_cv)[:3, :3], normal_opengl2opencv(img2normal(png[..., :3])))
    return world, mask

def test_view_names_match_dataset_loader():
    assert VIEW_NAMES == ("front", "front_right", "right", "back", "left", "front_left")

def test_canonicalize_centres_and_scales_to_target_extent():
    v = np.array([[0., 0., -1.0044], [0., 0., 0.9931], [-0.6968, -0.5755, 0.]])
    out = canonicalize_vertices(v)
    lo, hi = out.min(0), out.max(0)
    assert np.allclose((lo + hi) / 2, 0.0, atol=1e-6)
    assert np.isclose((hi - lo).max(), 1.5, atol=1e-6)

def test_canonicalize_maps_source_front_to_target_front():
    # InstantMesh front is +X; the target frame's front is -Y.
    out = canonicalize_vertices(np.array([[1., 0., 0.], [-1., 0., 0.]]))
    assert out[0][1] < 0 and abs(out[0][0]) < 1e-6

def test_canonicalize_preserves_up_axis():
    out = canonicalize_vertices(np.array([[0., 0., 1.], [0., 0., -1.]]))
    assert out[0][2] > 0 and abs(out[0][0]) < 1e-6 and abs(out[0][1]) < 1e-6

def test_canonicalize_rejects_degenerate_mesh():
    import pytest
    with pytest.raises(ValueError):
        canonicalize_vertices(np.zeros((4, 3)))

def test_canonicalize_rejects_nan_vertices():
    import pytest
    with pytest.raises(ValueError):
        canonicalize_vertices(np.array([[0., 0., 0.], [np.nan, 1., 1.]]))

def test_encode_normals_round_trips_through_the_real_loader():
    """Decode with datasets/ortho.py's own functions, not a reimplementation."""
    import sys
    sys.path.insert(0, "Wonder3D/instant-nsr-pl")
    from datasets.ortho import (
        img2normal, normal_opengl2opencv, camNormal2worldNormal, inv_RT, RT_opengl2opencv)

    rng = np.random.default_rng(0)
    n_world = rng.normal(size=(4, 4, 3))
    n_world /= np.linalg.norm(n_world, axis=-1, keepdims=True)

    r_front = load_front_rotation(FIXED_POSES)
    png = encode_normals(n_world, r_front)

    rt_front = np.loadtxt(f"{FIXED_POSES}/000_front_RT.txt")
    rt_cv = RT_opengl2opencv(rt_front)
    decoded = camNormal2worldNormal(
        inv_RT(rt_cv)[:3, :3], normal_opengl2opencv(img2normal(png.astype(np.float64))))

    assert np.allclose(decoded, n_world, atol=2 / 255)

@needs_gpu
@needs_owl
def test_render_produces_the_exact_loader_layout(tmp_path):
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)
    for v in VIEW_NAMES:
        assert (tmp_path / f"rgb_000_{v}.png").exists()
        assert (tmp_path / f"normals_000_{v}.png").exists()
        assert (tmp_path / "masked_colors" / f"rgb_000_{v}.png").exists()
        # The white background is load-bearing, not cosmetic: ortho.py:114-120 only
        # drops a pixel from the colour loss when it is both unmasked AND > 250 in
        # every channel, so a dark background would supervise colour on empty space.
        assert (np.array(Image.open(tmp_path / f"rgb_000_{v}.png"))[0, 0] > 250).all()

@needs_gpu
@needs_owl
def test_rendered_framing_matches_the_wonder3d_baseline(tmp_path):
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)
    fractions = verify_view_dir(str(tmp_path), resolution=256)
    assert all(abs(f - 0.75) < 0.03 for f in fractions.values())

@needs_gpu
@needs_owl
def test_subject_is_upright_not_vertically_flipped(tmp_path):
    """Review Focus 1. The owl's silhouette is wider at its base than at its crown,
    so the lower half of the front view must carry more foreground than the upper."""
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)
    a = np.array(Image.open(tmp_path / "normals_000_front.png"))[..., 3] > 127
    assert a[a.shape[0] // 2:].sum() > a[: a.shape[0] // 2].sum()

@needs_gpu
@needs_owl
def test_normals_and_masked_colors_share_one_mask(tmp_path):
    """Review Focus 4 - the loader thresholds the two alphas independently."""
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)
    for v in VIEW_NAMES:
        n = np.array(Image.open(tmp_path / f"normals_000_{v}.png"))[..., 3]
        c = np.array(Image.open(tmp_path / "masked_colors" / f"rgb_000_{v}.png"))[..., 3]
        assert np.array_equal(n, c)

def test_default_resolution_matches_dataset_imsize(tmp_path):
    """Review Focus 5."""
    import inspect
    assert inspect.signature(render_ortho_views).parameters["resolution"].default == 1024

def test_untextured_mesh_fails_loudly(tmp_path):
    """Review Focus 2 - a save_obj mesh has no .mtl; never render silent grey."""
    bare = tmp_path / "bare.obj"
    bare.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    with pytest.raises((ValueError, FileNotFoundError),
                       match="neither a texture map nor vertex colours"):
        render_ortho_views(str(bare), str(tmp_path / "out"), resolution=64)


def test_vertex_coloured_mesh_is_accepted_without_a_texture():
    """The untextured guard must not fire on a mesh that does carry colour.

    trimesh reports kind 'face' for a face-coloured mesh but still exposes
    vertex_colors, which is the non-obvious access _load_appearance relies on.
    """
    import trimesh
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                           faces=[[0, 1, 2]], process=False)
    mesh.visual.face_colors = [[255, 0, 0, 255]]
    assert mesh.visual.kind == "face"

    kind, attr, texture = _load_appearance(mesh)
    assert kind == "vertex" and texture is None
    assert np.allclose(attr, [[1.0, 0.0, 0.0]] * 3)


@needs_gpu
@needs_owl
def test_normals_of_every_view_are_encoded_in_the_front_camera_frame(tmp_path):
    """The loader decodes all six views with R_front, so the renderer must encode
    them that way too. Decoded through ortho.py's own functions, the right view's
    mean world normal must point along +X and the front view's along -Y; a
    per-view frame, or a scrambled view-to-pose mapping, breaks that."""
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)

    right, mask = decode_world_normals(tmp_path / "normals_000_right.png")
    assert right[mask].mean(axis=0)[0] > 0.4
    front, mask = decode_world_normals(tmp_path / "normals_000_front.png")
    assert front[mask].mean(axis=0)[1] < -0.4


@needs_gpu
@needs_owl
def test_verify_view_dir_rejects_a_missing_file(tmp_path):
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)
    (tmp_path / "normals_000_left.png").unlink()
    with pytest.raises(AssertionError, match="missing .*normals_000_left.png"):
        verify_view_dir(str(tmp_path), resolution=256)


@needs_gpu
@needs_owl
def test_verify_view_dir_rejects_a_wrong_sized_image(tmp_path):
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)
    path = tmp_path / "rgb_000_back.png"
    with Image.open(path) as im:
        shrunk = im.resize((128, 128))
    shrunk.save(path)
    with pytest.raises(AssertionError, match=r"is \(128, 128\), expected \(256, 256\)"):
        verify_view_dir(str(tmp_path), resolution=256)


@needs_gpu
@needs_owl
def test_verify_view_dir_reports_every_badly_framed_view_not_just_the_first(tmp_path):
    """Task 3 compares two candidate renders by their six diagnostics, so the
    verifier must not hide five failures behind the first."""
    render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256)
    with pytest.raises(AssertionError) as excinfo:
        verify_view_dir(str(tmp_path), resolution=256, expected_fraction=0.9)
    message = str(excinfo.value)
    assert all(f"{v} fills" in message for v in VIEW_NAMES)


BASELINE = os.path.join(REPO_ROOT, "Wonder3D/instant-nsr-pl/exp/mesh-ortho-owl_1/ckpts/epoch=0-step=5000.ckpt")
NEW = os.path.join(REPO_ROOT, "Wonder3D/instant-nsr-pl/exp/mesh-ortho-instantmesh-owl_1/ckpts/epoch=0-step=5000.ckpt")


@pytest.mark.skipif(not os.path.exists(NEW), reason="run scripts/run_coarse3d_instantmesh.sh first")
def test_checkpoint_state_dict_matches_the_baseline_contract():
    """Stage II loads 'model.geometry' and 'model.texture' prefixes by name
    (threestudio/systems/base.py:261-350), so the key sets must be identical."""
    base = torch.load(BASELINE, map_location="cpu", weights_only=False)["state_dict"]
    new = torch.load(NEW, map_location="cpu", weights_only=False)["state_dict"]
    assert set(new) == set(base)
    assert {k: v.shape for k, v in new.items()} == {k: v.shape for k, v in base.items()}
    assert any(k.startswith("model.geometry.") for k in new)
    assert any(k.startswith("model.texture.") for k in new)
    assert all(torch.isfinite(v).all() for v in new.values() if v.is_floating_point())


def test_coarse3d_path_includes_the_suffix():
    """run.py:79 omitted {suffix} while the other sites included it, so a
    _clipdrop-background-removal asset never skipped correctly."""
    from run import coarse3d_ckpt_path
    p = coarse3d_ckpt_path("owl_1", "_clipdrop-background-removal", "wonder3d")
    assert "owl_1_clipdrop-background-removal" in p
    assert p.endswith("ckpts/epoch=0-step=5000.ckpt")


def test_backends_do_not_share_an_experiment_directory():
    from run import coarse3d_ckpt_path
    assert coarse3d_ckpt_path("owl_1", "", "wonder3d") \
        != coarse3d_ckpt_path("owl_1", "", "instantmesh")


def test_unknown_backend_is_rejected():
    from run import coarse3d_ckpt_path
    with pytest.raises(ValueError):
        coarse3d_ckpt_path("owl_1", "", "wonder9000")


# --- Framing for subjects that are not taller than wide -----------------------------
# canonicalize_vertices scales the LARGEST bbox extent to 1.5, while the rendered height
# is the Z extent. The owl is Z-binding so it lands on the baseline's 0.75; a
# wider-than-tall subject (e.g. data/concept_images/elevation_0/fantastical_diorama_0.png)
# legitimately renders shorter, and verify_view_dir must be told so.

def _wide_mesh(extents=(2.0, 1.0, 0.5)):
    """A box wider and deeper than it is tall, carrying colour so it renders."""
    import trimesh
    mesh = trimesh.creation.box(extents=extents)
    mesh.visual.face_colors = [[200, 30, 30, 255]] * len(mesh.faces)
    return mesh


def test_expected_height_fraction_is_not_0_75_for_a_wider_than_tall_mesh():
    canonical = canonicalize_vertices(_wide_mesh().vertices)
    # largest extent 2.0 -> scale 1.5/2.0 = 0.75 -> z extent 0.375 -> 0.375/2 frame
    assert np.isclose(expected_height_fraction(canonical), 0.1875, atol=1e-9)


def test_expected_height_fraction_is_0_75_for_a_z_binding_mesh():
    """The owl's case: Z is the largest extent, so the baseline's 0.75 falls out."""
    canonical = canonicalize_vertices(_wide_mesh(extents=(1.0, 1.0, 2.0)).vertices)
    assert np.isclose(expected_height_fraction(canonical), 0.75, atol=1e-9)


@needs_gpu
def test_a_wider_than_tall_mesh_verifies_against_its_own_expected_fraction(tmp_path):
    """A correct render of a wide subject must pass --verify. Hard-coded 0.75 rejected it."""
    wide = tmp_path / "wide.ply"
    _wide_mesh().export(str(wide))

    expected = render_ortho_views(str(wide), str(tmp_path / "views"), resolution=256)
    assert np.isclose(expected, 0.1875, atol=1e-9)

    fractions = verify_view_dir(str(tmp_path / "views"), resolution=256,
                                expected_fraction=expected)
    assert len(fractions) == len(VIEW_NAMES)
    assert all(abs(f - expected) < 0.03 for f in fractions.values())

    # And the old hard-coded expectation would have failed this good render.
    with pytest.raises(AssertionError, match="fills"):
        verify_view_dir(str(tmp_path / "views"), resolution=256, expected_fraction=0.75)


@needs_gpu
@needs_owl
def test_render_returns_the_fraction_verify_should_expect(tmp_path):
    assert np.isclose(render_ortho_views(OWL_OBJ, str(tmp_path), resolution=256),
                      0.75, atol=0.005)


# --- The composed shell command (run.py's entry point for this backend) -------------

def test_instantmesh_command_uses_bash_not_sh():
    """/bin/sh is dash here and dies on the script's `set -o pipefail` -- and run_bash()
    ignores exit codes, so run.py would print success. This is the whole defect."""
    from run import instantmesh_coarse3d_command
    cmd = instantmesh_coarse3d_command("owl_1", "", "0", 30000, "/m/owl_1.obj")
    assert "bash scripts/run_coarse3d_instantmesh.sh" in cmd
    assert "sh scripts/run_coarse3d_instantmesh.sh" not in cmd.replace("bash scripts", "")


def test_instantmesh_command_carries_the_path_and_python_prefix():
    """PYTHON= alone is not enough: nerfacc JITs with the first nvcc on PATH."""
    from run import instantmesh_coarse3d_command
    cmd = instantmesh_coarse3d_command("owl_1", "", "0", 30000, "/m/owl_1.obj")
    assert cmd.startswith("PATH=")
    assert ":$PATH PYTHON=python " in cmd
    assert "/envs/themestation/bin:$PATH" in cmd
    assert "~" not in cmd.split(" ")[0]  # the env bin must be expanded, not a literal ~


def test_instantmesh_command_passes_four_positional_args_with_an_absolute_mesh_path():
    from run import instantmesh_coarse3d_command
    cmd = instantmesh_coarse3d_command(
        "owl_1", "_clipdrop-background-removal", "2", 30001, "InstantMesh/out/owl_1.obj")
    positional = cmd.split("bash scripts/run_coarse3d_instantmesh.sh ")[1].split()
    assert len(positional) == 4
    scene, gpu, port, mesh = positional
    assert scene == "owl_1_clipdrop-background-removal"
    assert (gpu, port) == ("2", "30001")
    assert os.path.isabs(mesh) and mesh.endswith("InstantMesh/out/owl_1.obj")


def test_coarse_3d_backend_defaults_to_wonder3d():
    """The entire safety argument for existing users rests on this default."""
    from run import build_arg_parser
    args = build_arg_parser().parse_args(["--port", "30000"])
    assert args.coarse_3d_backend == "wonder3d"


def test_coarse_3d_backend_rejects_an_unknown_value():
    from run import build_arg_parser
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--port", "30000", "--coarse_3d_backend", "wonder9000"])


def test_run_batch_forwards_the_coarse_3d_backend_to_each_child():
    """Without this, a --run_batch run silently falls back to wonder3d."""
    from run import build_arg_parser, batch_child_options
    args = build_arg_parser().parse_args(
        ["--port", "30000", "--get_coarse_3d", "--coarse_3d_backend", "instantmesh"])
    options = batch_child_options(args)
    assert "--get_coarse_3d " in options
    assert "--coarse_3d_backend instantmesh" in options


def test_run_batch_does_not_pass_a_backend_without_get_coarse_3d():
    from run import build_arg_parser, batch_child_options
    args = build_arg_parser().parse_args(["--port", "30000", "--train_dreambooth"])
    options = batch_child_options(args)
    assert "--coarse_3d_backend" not in options
    assert options.strip() == "--train_dreambooth"


# --- The shell script itself --------------------------------------------------------

needs_script = pytest.mark.skipif(
    not os.path.exists(COARSE3D_SH),
    reason="scripts/run_coarse3d_instantmesh.sh is git-ignored (*.sh); needs git add -f")


@needs_script
def test_coarse3d_script_parses_as_bash():
    """Nothing else in this suite even parses that file."""
    done = subprocess.run(["bash", "-n", COARSE3D_SH], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@needs_script
def test_coarse3d_script_reaches_its_usage_check_under_bash():
    """Under sh (dash) it died on `set -o pipefail` at line 9, before this check."""
    done = subprocess.run(["bash", COARSE3D_SH], capture_output=True, text=True,
                          cwd=REPO_ROOT)
    assert done.returncode == 2
    assert "usage:" in done.stderr
    assert "pipefail" not in done.stderr


@needs_script
def test_coarse3d_script_refuses_to_fit_into_an_existing_experiment_dir(tmp_path):
    """Lightning would write epoch=0-step=5000-v1.ckpt and no consumer reads that name,
    so a silent re-run would keep evaluating the FIRST fit's geometry."""
    mesh = tmp_path / "m.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    exp_root = os.path.join(REPO_ROOT, "Wonder3D", "instant-nsr-pl", "exp")
    scene = "pytest-existing-expdir-guard"
    exp_dir = os.path.join(exp_root, f"mesh-ortho-instantmesh-{scene}")
    os.makedirs(exp_dir, exist_ok=False)
    try:
        done = subprocess.run([COARSE3D_SH, scene, "0", "30000", str(mesh)],
                              capture_output=True, text=True, cwd=REPO_ROOT)
    finally:
        os.rmdir(exp_dir)
    assert done.returncode == 3
    assert "already exists" in done.stderr and exp_dir in done.stderr
