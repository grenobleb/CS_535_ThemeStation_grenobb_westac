#!/usr/bin/env python3
"""Measure the relative azimuth offset between two coarse-3D assets.

Why this exists
---------------
Milestone 5's InstantMesh-initialised asset came out visibly worse than the Wonder3D
baseline, and the suspected cause was a residual rotation left by the ortho-view
canonicalisation in `scripts/instantmesh_ortho_views.py` (which applies Rz(-90 deg) to
map InstantMesh's front = +X onto ThemeStation's front = -Y). If the two assets sat at
different azimuths, every per-view contextual-loss target would be misaligned.

Method
------
A character like these owls is approximately bilaterally symmetric about its sagittal
plane, and that plane CONTAINS the front axis. For each candidate plane through the Z
axis with normal n(theta) = (cos t, sin t, 0), reflect the surface samples across the
plane and measure the distance to the nearest original sample. The true symmetry plane
minimises that distance.

The absolute angle is NOT the interesting number: a character posed with a turned head
has an intrinsic asymmetry, so its symmetry plane sits away from the nominal convention
no matter which pipeline reconstructed it. The DIFFERENCE between the two assets'
angles is what matters, because it cancels that shared intrinsic asymmetry -- it is the
same character in both -- and it is exactly the angle the per-view targets would be
misaligned by.

Both inputs must be in the same world frame. The instant-nsr-pl marching-cubes exports
(`exp/<run>/save/it5000-mc192.obj`) satisfy this: both fits use the same `fixed_poses`
convention (front = -Y, right = +X).

Usage
-----
    python scripts/measure_azimuth_offset.py REFERENCE.obj COMPARAND.obj [--seeds N]

Result on 2026-12-01 for owl_1 (reference = Wonder3D, comparand = InstantMesh):
    wonder3d    -23.50 deg +/- 0.00
    instantmesh -29.05 deg +/- 0.10
    relative offset -5.55 deg -- far too small to explain the quality gap.
"""
import argparse
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

COARSE_STEP = 2.0
FINE_STEP = 0.25
FINE_HALF_WIDTH = 3.0


def symmetry_plane_angle(path, n_points, seed):
    """Angle (deg, in [-90, 90)) of the bilateral symmetry plane's normal from +X."""
    mesh = trimesh.load(path, process=False, force="mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, n_points, seed=seed)
    pts = np.asarray(pts, dtype=np.float64)
    pts -= (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    tree = cKDTree(pts)

    def residual(theta_deg):
        t = np.deg2rad(theta_deg)
        normal = np.array([np.cos(t), np.sin(t), 0.0])
        reflected = pts - 2.0 * np.outer(pts @ normal, normal)
        dist, _ = tree.query(reflected, k=1)
        return float(dist.mean())

    # a plane at theta and at theta+180 are the same plane, so sweep 180 deg
    best = min(((th, residual(th)) for th in np.arange(0.0, 180.0, COARSE_STEP)),
               key=lambda kv: kv[1])
    best = min(((th, residual(th)) for th in np.arange(best[0] - FINE_HALF_WIDTH,
                                                       best[0] + FINE_HALF_WIDTH,
                                                       FINE_STEP)),
               key=lambda kv: kv[1])
    angle = best[0] - 180.0 if best[0] >= 90.0 else best[0]
    return angle, best[1]


def measure(path, label, n_points, seeds):
    angles = []
    for seed in range(seeds):
        angle, resid = symmetry_plane_angle(path, n_points, seed)
        angles.append(angle)
    angles = np.array(angles)
    print(f"{label:>24}: {angles.mean():+7.2f} deg  (sd {angles.std():.2f}, "
          f"{seeds} seed{'s' if seeds != 1 else ''})")
    return angles


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", help="reference mesh (e.g. the Wonder3D coarse fit)")
    p.add_argument("comparand", help="mesh to compare (e.g. the InstantMesh coarse fit)")
    p.add_argument("--points", type=int, default=40000,
                   help="surface samples per mesh (default 40000)")
    p.add_argument("--seeds", type=int, default=5,
                   help="repeats, to report the spread (default 5)")
    args = p.parse_args()

    print("Both meshes must be in the same world frame for this to mean anything.\n")
    ref = measure(args.reference, "reference", args.points, args.seeds)
    cmp_ = measure(args.comparand, "comparand", args.points, args.seeds)

    delta = cmp_.mean() - ref.mean()
    if delta > 90.0:
        delta -= 180.0
    elif delta < -90.0:
        delta += 180.0
    spread = float(np.hypot(ref.std(), cmp_.std()))

    print(f"\nrelative azimuth offset: {delta:+.2f} deg  (combined sd {spread:.2f} deg)")
    if abs(delta) <= 2.0 * spread:
        print("NOT resolvable above the method's own noise.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
