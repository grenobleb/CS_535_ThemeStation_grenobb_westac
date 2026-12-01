#!/usr/bin/env python
"""Render a textured, exported ThemeStation mesh from four azimuths (CS535, milestone 5).

    python scripts/render_exported_mesh.py MODEL.obj TEXTURE.jpg OUT_PREFIX

Writes OUT_PREFIX_a.png .. OUT_PREFIX_d.png at azimuth 0, 90, 180, 270 degrees, 768x768,
white background, 10 degrees of elevation. Needs a CUDA GPU, nvdiffrast and trimesh (the
`themestation` env). results/milestone5-stage2-instantmesh/mesh_renders_instantmesh_exported_4views.png
is these four tiled side by side with azimuth labels.

Frame convention assumed: the model is Z-UP (as exported by threestudio); azimuth rotates about
Z, elevation tilts toward +Z. The camera is orthographic (no perspective), the model is centred
on its bounding box and scaled so its largest extent fits. The camera is this script's own, NOT
ThemeStation's, so these are inspection renders, not the pipeline's views. Unlit: the texture
is shown as-is. Azimuth 0 is the model's own front only if the export is oriented that way.
"""
import os
import sys

import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh
from PIL import Image


def main(obj, tex, out):
    m = trimesh.load(obj, process=False, force='mesh')
    V = np.asarray(m.vertices, np.float32)
    F = np.asarray(m.faces, np.int32)
    if getattr(m.visual, 'uv', None) is None:
        sys.exit(f'{obj} has no UV coordinates; cannot texture it')
    UV = np.asarray(m.visual.uv, np.float32)
    T = np.asarray(Image.open(tex).convert('RGB'), np.float32) / 255
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    dev = 'cuda'
    V = V - (V.min(0) + V.max(0)) / 2
    V /= np.abs(V).max()
    Vt = torch.tensor(V, device=dev)
    Ft = torch.tensor(F, device=dev)
    UVt = torch.tensor(UV, device=dev)
    Tt = torch.tensor(T, device=dev)[None].flip(1)  # OBJ v origin is bottom-left
    ctx = dr.RasterizeCudaContext()

    def view(az, el=10):
        a, e = np.radians(az), np.radians(el)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], np.float32)
        Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]], np.float32)
        P = Vt @ torch.tensor((Rx @ Rz).T, device=dev)
        x, y, z = P[:, 0], P[:, 2], P[:, 1]
        s = 0.9
        clip = torch.stack([x * s, y * s, z * 0.5, torch.ones_like(x)], 1)[None]
        rast, _ = dr.rasterize(ctx, clip, Ft, (768, 768))
        uv, _ = dr.interpolate(UVt[None], rast, Ft)
        col = dr.texture(Tt, uv, filter_mode='linear')
        mask = (rast[..., 3:] > 0).float()
        col = col * mask + (1 - mask)
        return (col[0].flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

    for name, az in [('a', 0), ('b', 90), ('c', 180), ('d', 270)]:
        Image.fromarray(view(az)).save(f'{out}_{name}.png')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
