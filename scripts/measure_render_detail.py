#!/usr/bin/env python
"""Variance of the Laplacian inside the object mask, plus mean saturation.

Usage: python scripts/measure_render_detail.py RENDER.png

Validation renders are TWO panels side by side: RGB on the left over a white
background, a normal map on the right over black. Only the LEFT panel (left
half of the image width) is measured; the object mask is pixels whose mean RGB
is below a background threshold (white background). The Laplacian uses a
4-neighbour kernel on the mean-of-RGB grey image; its variance is taken over
mask pixels only. Mean saturation (HSV S, 0..1) is over the same mask.
This counts incoherent noise as detail, so it is not a quality measure.

Milestone-5 numbers (CS535_README.md, Measurement 3), it{N}-0.png:
  InstantMesh run  step 0 -> 1204, step 5000 -> 1745
  Wonder3D base    step 0 -> 1709, step 5000 -> 3465
  in outputs/instantmesh/owl_1/save/ and outputs/demo/owl_1/save/.

Threshold sensitivity (measured on the real renders): three of the four are flat
to <=1% for thresholds above 230. The Wonder3D step-5000 render is not: it gives
3907 / 3464 / 3325 at thresholds 200 / 245 / 254 (about +-8%), because it has
12,875 pixels at grey 200-245 and 3,134 at 245-255. The published ~2x
InstantMesh-vs-Wonder3D ratio survives any reasonable threshold, but do not treat
single-digit differences in this metric as real.
"""
import argparse
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import convolve

KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
BG_THRESHOLD = 245


def measure(path, threshold=BG_THRESHOLD):
    img = np.asarray(Image.open(path).convert("RGB"))
    left = img[:, : img.shape[1] // 2].astype(np.float64)
    grey = left.mean(axis=2)
    mask = grey < threshold
    lap = convolve(grey, KERNEL, mode="reflect")
    mx, mn = left.max(axis=2), left.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    n = int(mask.sum())
    return {
        "laplacian_variance": float(lap[mask].var()) if n else 0.0,
        "mean_saturation": float(sat[mask].mean()) if n else 0.0,
        "mask_pixels": n,
        "mask_fraction": n / mask.size,
        "params": {
            "path": str(path), "panel": "left",
            "panel_width": int(left.shape[1]), "image_size": list(img.shape[:2][::-1]),
            "background_threshold": threshold,
            "mask": "mean(RGB) < threshold",
            "kernel": KERNEL.astype(int).tolist(),
            "grey": "mean of RGB", "border": "scipy reflect",
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("render")
    ap.add_argument("--threshold", type=float, default=BG_THRESHOLD)
    args = ap.parse_args(argv)
    r = measure(args.render, args.threshold)
    print(json.dumps(r, indent=2))
    print(f"laplacian_variance={r['laplacian_variance']:.1f} mean_saturation={r['mean_saturation']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
