#!/usr/bin/env python
"""Symmetric Chamfer distance between two meshes' surface samples.

Usage: python scripts/measure_shape_drift.py A.obj B.obj [--points N] [--seeds N]

Convention (unrecorded before, and the reason this script exists):
  * load: trimesh.load(path, process=False, force="mesh")
  * sample 30000 surface points per mesh, seed 0 (same seed for both meshes, so
    identical meshes score exactly 0; --seeds N uses seeds 0..N-1 and averages)
  * centre on the bounding box of the SAMPLED points, divide by the max absolute
    coordinate (half-extent 1, object spans 2 units) -- "half-extent", default
  * distance = 0.5*(mean NN A->B + mean NN B->A), unsquared
  --normalisation unit-extent divides by max bbox extent instead (object spans 1
  unit); every distance is then exactly half the default. Default is half-extent
  because that is what produced the published figures.

Milestone-5 numbers this script is meant to be checked against
(CS535_README.md, Measurement 2):
  coarse, InstantMesh vs Wonder3D   0.05984
  post-DSD, InstantMesh vs Wonder3D 0.05811
  InstantMesh coarse -> post-DSD    0.01918
  Wonder3D coarse -> post-DSD       0.01814
Meshes: Wonder3D/instant-nsr-pl/exp/mesh-ortho-{instantmesh-,}owl_1/save/it5000-mc192.obj
and outputs/{instantmesh,demo}/owl_1/save/it5000-export/model.obj.

Vertex counts: trimesh.load splits vertices at UV seams, so it reports more
vertices than the file has `v` records. Counts printed here are both,
labelled "loaded_vertices" and "v_records".
"""
import argparse
import json
import sys

import numpy as np
import scipy
import trimesh
from scipy.spatial import cKDTree

DEFAULT_POINTS = 30000


def load_mesh(path):
    m = trimesh.load(path, force="mesh", process=False)
    return m


def count_v_records(path):
    n = 0
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                n += 1
    return n


NORMALISATIONS = ("half-extent", "unit-extent")


def normalise(points, mode="half-extent"):
    """Centre on the bounding box of the SAMPLED points, then scale.

    half-extent (default, matches published figures): divide by max |coordinate|,
        so the object spans 2 units.
    unit-extent: divide by the max bounding-box extent, so it spans 1 unit
        (halves every distance).
    """
    points = np.asarray(points, dtype=np.float64)
    points = points - (points.min(0) + points.max(0)) / 2.0
    if mode == "half-extent":
        return points / np.abs(points).max()
    if mode == "unit-extent":
        return points / (points.max(0) - points.min(0)).max()
    raise ValueError(mode)


def sample_normalised(mesh, points, seed, mode="half-extent"):
    pts, _ = trimesh.sample.sample_surface(mesh, points, seed=seed)
    return normalise(pts, mode)


def chamfer_points(pa, pb):
    d_ab = cKDTree(pb).query(pa)[0]
    d_ba = cKDTree(pa).query(pb)[0]
    return 0.5 * (d_ab.mean() + d_ba.mean())


def chamfer_meshes(ma, mb, points=DEFAULT_POINTS, seeds=(0,), mode="half-extent"):
    per_seed = [float(chamfer_points(sample_normalised(ma, points, s, mode),
                                     sample_normalised(mb, points, s, mode)))
                for s in seeds]
    return per_seed


def chamfer_files(a, b, points=DEFAULT_POINTS, seeds=(0,), mode="half-extent"):
    ma, mb = load_mesh(a), load_mesh(b)
    per_seed = chamfer_meshes(ma, mb, points, list(seeds), mode)
    return {
        "mean": float(np.mean(per_seed)),
        "per_seed": per_seed,
        "params": {
            "a": str(a), "b": str(b), "points": points, "seeds": list(seeds),
            "normalisation": mode + " (bbox centre of sampled points; half-extent = divide by max abs coordinate)",
            "load": "trimesh.load(process=False, force=mesh)",
            "seeding": "same seed used for both meshes; seeds are 0..N-1; mean over seeds",
            "versions": {"trimesh": trimesh.__version__, "numpy": np.__version__,
                         "scipy": scipy.__version__},
            "distance": "0.5*(mean NN A->B + mean NN B->A), unsquared",
        },
        "a_loaded_vertices": int(len(ma.vertices)), "a_v_records": count_v_records(a),
        "b_loaded_vertices": int(len(mb.vertices)), "b_v_records": count_v_records(b),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--points", type=int, default=DEFAULT_POINTS)
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds (0..N-1)")
    ap.add_argument("--normalisation", choices=NORMALISATIONS, default="half-extent")
    args = ap.parse_args(argv)
    r = chamfer_files(args.a, args.b, args.points, list(range(args.seeds)), args.normalisation)
    print(json.dumps(r, indent=2))
    print(f"chamfer={r['mean']:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
