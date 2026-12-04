"""Render an InstantMesh textured mesh as the six ThemeStation ortho views.

The geometry helpers are pure CPU math: canonicalise InstantMesh's frame (Z-up,
front +X) into the frame the NeuS fitting code expects (Z-up, front -Y, right +X),
and encode world normals the way Wonder3D/instant-nsr-pl/datasets/ortho.py decodes
them. render_ortho_views rasterises with nvdiffrast and writes exactly the directory
layout that loader's load_a_prediction reads.
"""
import argparse
import os

import numpy as np

VIEW_NAMES = ("front", "front_right", "right", "back", "left", "front_left")

# Repo-relative default so callers need not pass it; same poses the loader uses.
FIXED_POSES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Wonder3D", "instant-nsr-pl", "datasets", "fixed_poses")

# The fitting code's ortho camera spans exactly 2 world units in x and in y:
# Wonder3D/instant-nsr-pl/models/ray_utils.py builds ray origins as
# ((i/W)-0.5)*2 and ((j/H)-0.5)*2. A CANONICAL_EXTENT-sized subject therefore
# fills CANONICAL_EXTENT / ORTHO_FRAME_EXTENT = 0.75 of the frame.
ORTHO_FRAME_EXTENT = 2.0
CANONICAL_EXTENT = 1.5

# Depth clip range. The cameras sit 1.3 (axis views) or 1.838 (diagonal views)
# from the origin and the canonical subject reaches at most 0.75 * sqrt(2) ~ 1.06
# along any view axis, so camera-space depth stays inside [0.55, 2.90]: the near
# bound is an axis view's 1.3 - 0.75, the far bound a diagonal's 1.838 + 1.06.
CAMERA_NEAR, CAMERA_FAR = 0.1, 3.0


def canonicalize_vertices(vertices, target_extent=1.5, z_rotation_deg=-90.0):
    """Recentre on the origin, scale so the largest bbox extent is target_extent,
    then rotate about Z by z_rotation_deg (default maps +X front to -Y front)."""
    v = np.asarray(vertices, dtype=np.float64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    extent = (hi - lo).max()
    if not np.isfinite(extent) or extent < 1e-8:
        raise ValueError("Degenerate mesh: bounding-box extent is ~0 or non-finite")
    v = (v - (lo + hi) / 2.0) * (target_extent / extent)
    t = np.deg2rad(z_rotation_deg)
    c, s = np.cos(t), np.sin(t)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return v @ rz.T


def expected_height_fraction(canonical_vertices):
    """Fraction of the rendered frame height a canonicalised mesh fills.

    Every one of the six cameras has world Z as its up axis, so the rendered height is
    the mesh's Z extent measured against the ortho frame's 2 world units. Only for a
    subject whose Z extent is its LARGEST (a taller-than-wide owl) does canonicalisation
    put 1.5 units on Z and give the baseline's 0.75; a wider-than-tall subject is scaled
    by its X or Y extent and legitimately fills less. This is what verify_view_dir must
    be told to expect, instead of assuming 0.75.
    """
    v = np.asarray(canonical_vertices, dtype=np.float64)
    z_extent = float(v[:, 2].max() - v[:, 2].min())
    return z_extent / ORTHO_FRAME_EXTENT


def load_front_rotation(fixed_poses_dir):
    """Return the 3x3 OpenGL rotation from 000_front_RT.txt."""
    rt = np.loadtxt(os.path.join(fixed_poses_dir, "000_front_RT.txt"))
    return rt[:3, :3]


def encode_normals(n_world, r_front):
    """Encode (H,W,3) world normals as a uint8 PNG array: n_png = R_front . n_world.

    The loader's two diag(1,-1,-1) OpenGL<->OpenCV flips cancel, so none is applied here.
    """
    n_png = np.asarray(n_world, dtype=np.float64) @ np.asarray(r_front).T
    return np.clip((n_png * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def _ortho_projection():
    """OpenGL orthographic projection for the loader's ortho camera.

    Camera x and y already span [-1, 1] -- the half-extent the loader's ray
    origins assume -- so they pass straight through to NDC; only depth needs
    remapping, from camera z in [-far, -near] to NDC z in [-1, 1].
    """
    n, f = CAMERA_NEAR, CAMERA_FAR
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -2.0 / (f - n), -(f + n) / (f - n)],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _load_appearance(mesh):
    """Return (kind, per_vertex_attr, texture) for a loaded mesh.

    kind is "texture" (attr is (N,2) uv, texture is (H,W,3) float in [0,1]) or
    "vertex" (attr is (N,3) float colour, texture is None). Raises ValueError when
    the mesh carries neither: trimesh substitutes a default flat grey for an .obj
    with no .mtl, and rendering that would feed the NeuS fit a textureless subject
    without any error.
    """
    visual = mesh.visual
    uv = getattr(visual, "uv", None)
    image = getattr(getattr(visual, "material", None), "image", None)
    if uv is not None and len(uv) == len(mesh.vertices) and image is not None:
        texture = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        # OBJ texture coordinates put v=0 at the bottom of the image, while the
        # PIL array's row 0 is its top, so v is flipped to index the array.
        uv = np.asarray(uv, dtype=np.float32).copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        return "texture", uv, texture
    if getattr(visual, "kind", None) in ("vertex", "face"):
        colors = np.asarray(visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
        return "vertex", colors, None
    raise ValueError(
        "Mesh has neither a texture map nor vertex colours: "
        "refusing to render untextured grey")


def render_ortho_views(obj_path, out_dir, resolution=1024, z_rotation_deg=-90.0,
                       fixed_poses_dir=FIXED_POSES_DIR):
    """Render obj_path as the six ortho views datasets/ortho.py expects in out_dir.

    Writes rgb_000_<view>.png (RGB, white background), normals_000_<view>.png
    (RGBA, RGB = world normals in the front camera's frame) and
    masked_colors/rgb_000_<view>.png (RGBA) for every name in VIEW_NAMES. The two
    alpha channels are the same binary silhouette, because the loader thresholds
    them independently.

    Returns the frame-height fraction these views should show, computed from the
    canonicalised mesh (see expected_height_fraction), to hand to verify_view_dir.
    """
    import nvdiffrast.torch as dr
    import torch
    import trimesh
    from PIL import Image

    mesh = trimesh.load(obj_path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{obj_path} did not load as a single mesh: got {type(mesh)}")
    kind, attr, texture = _load_appearance(mesh)

    # Normals come from the canonicalised geometry so they are already world
    # normals in the target frame; encode_normals then rotates them into the
    # front camera's frame, which is the one the loader assumes for all six views.
    canonical = trimesh.Trimesh(
        vertices=canonicalize_vertices(mesh.vertices, CANONICAL_EXTENT, z_rotation_deg),
        faces=mesh.faces, process=False)
    r_front = load_front_rotation(fixed_poses_dir)

    device = "cuda"

    def to_gpu(array, dtype=torch.float32):
        # np.array copies: trimesh's cached arrays are read-only, which torch warns about.
        return torch.as_tensor(np.array(array), dtype=dtype, device=device)

    ctx = dr.RasterizeCudaContext(device=device)
    tri = to_gpu(canonical.faces, torch.int32)
    pos = to_gpu(np.concatenate(
        [canonical.vertices, np.ones((len(canonical.vertices), 1))], axis=1))
    nrm = to_gpu(canonical.vertex_normals)[None]
    attr_t = to_gpu(attr)[None]
    tex_t = None if texture is None else to_gpu(texture)[None]

    proj = _ortho_projection()
    os.makedirs(os.path.join(out_dir, "masked_colors"), exist_ok=True)

    for view in VIEW_NAMES:
        w2c = np.eye(4)
        w2c[:3, :] = np.loadtxt(os.path.join(fixed_poses_dir, f"000_{view}_RT.txt"))
        mvp = torch.as_tensor(proj @ w2c, dtype=torch.float32, device=device)
        clip = (pos @ mvp.T)[None]

        rast, _ = dr.rasterize(ctx, clip, tri, resolution=(resolution, resolution))
        interp, _ = dr.interpolate(attr_t, rast, tri)
        rgb = dr.texture(tex_t, interp, filter_mode="linear") if kind == "texture" else interp
        # nrm already holds world normals (taken from the canonicalised mesh), so
        # what comes back is world, not camera: no per-view rotation happens here.
        n_interp, _ = dr.interpolate(nrm, rast, tri)
        n_world = torch.nn.functional.normalize(n_interp, dim=-1, eps=1e-8)

        # nvdiffrast follows OpenGL: row 0 of its output is the BOTTOM of the
        # image, while datasets/ortho.py reads row 0 as the top (its ray origins
        # make camera y grow with the row index). Flip, or every view -- and the
        # 3D model fitted from them -- comes out upside down.
        mask = np.flipud((rast[0, ..., 3] > 0).cpu().numpy())
        rgb = np.flipud(np.clip(rgb[0].cpu().numpy(), 0.0, 1.0))
        n_world = np.flipud(n_world[0].cpu().numpy())

        alpha = (mask * 255).astype(np.uint8)
        color = (rgb * 255.0).round().astype(np.uint8)

        Image.fromarray(np.dstack([encode_normals(n_world, r_front), alpha])).save(
            os.path.join(out_dir, f"normals_000_{view}.png"))
        Image.fromarray(np.where(mask[..., None], color, np.uint8(255))).save(
            os.path.join(out_dir, f"rgb_000_{view}.png"))
        Image.fromarray(np.dstack([np.where(mask[..., None], color, np.uint8(0)), alpha])).save(
            os.path.join(out_dir, "masked_colors", f"rgb_000_{view}.png"))

    return expected_height_fraction(canonical.vertices)


def verify_view_dir(out_dir, resolution=1024, expected_fraction=0.75, tolerance=0.03):
    """Check out_dir against the loader's layout and return view -> framing fraction.

    The fraction is the height of the alpha bounding box over the image height: every
    camera's up axis is world Z, so this measures the subject's Z extent against the
    frame. Raises AssertionError on a missing file, a wrong image size, or framing
    outside expected_fraction +/- tolerance.

    expected_fraction must come from the mesh -- pass what render_ortho_views returns.
    The 0.75 default is only correct for a subject whose Z extent is its largest
    (the Wonder3D baseline's framing); a wider-than-tall subject correctly renders
    shorter, and checking it against 0.75 would reject a perfectly good render.

    Every view is measured before anything is raised, and the AssertionError lists
    all the problems at once: a caller comparing two candidate renders needs all
    six diagnostics, not just the first bad one.
    """
    from PIL import Image

    fractions = {}
    problems = []
    for view in VIEW_NAMES:
        paths = [os.path.join(out_dir, f"rgb_000_{view}.png"),
                 os.path.join(out_dir, f"normals_000_{view}.png"),
                 os.path.join(out_dir, "masked_colors", f"rgb_000_{view}.png")]
        missing = [path for path in paths if not os.path.exists(path)]
        if missing:
            problems.extend(f"missing {path}" for path in missing)
            continue
        for path in paths:
            with Image.open(path) as im:
                if im.size != (resolution, resolution):
                    problems.append(
                        f"{path} is {im.size}, expected {(resolution, resolution)}")

        with Image.open(paths[1]) as im:
            alpha = np.array(im)[..., 3] > 0.5 * 255
        rows = np.flatnonzero(alpha.any(axis=1))
        if not rows.size:
            problems.append(f"{paths[1]} has an empty silhouette")
            continue
        fraction = float(rows[-1] - rows[0] + 1) / alpha.shape[0]
        fractions[view] = fraction
        if abs(fraction - expected_fraction) >= tolerance:
            problems.append(
                f"{view} fills {fraction:.3f} of the frame, expected "
                f"{expected_fraction} +/- {tolerance}")

    assert not problems, f"{out_dir} is not a valid ortho view dir:\n  " + \
        "\n  ".join(problems)
    return fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obj", required=True, help="InstantMesh textured .obj")
    parser.add_argument("--out-dir", required=True, help="directory to write the six views to")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--z-rotation-deg", type=float, default=-90.0)
    parser.add_argument("--verify", action="store_true",
                        help="check the written views and print each framing fraction")
    args = parser.parse_args()

    expected = render_ortho_views(args.obj, args.out_dir, resolution=args.resolution,
                                  z_rotation_deg=args.z_rotation_deg)
    if args.verify:
        # The expectation comes from this mesh's canonicalised Z extent, not from the
        # owl's 0.75: a wider-than-tall subject fills less of the frame and is correct.
        print(f"expected height fraction: {expected:.4f}")
        fractions = verify_view_dir(args.out_dir, resolution=args.resolution,
                                    expected_fraction=expected)
        for view, fraction in fractions.items():
            print(f"{view}: {fraction:.4f}")


if __name__ == "__main__":
    main()
