#!/usr/bin/env python
"""Mean CLIP image-image cosine similarity between a concept image and renders.

Usage: python scripts/measure_concept_similarity.py --concept IMG --renders DIR [--views N]

This is the pre-registered perceptual quality metric for milestone 6. Choice of
CLIP over LPIPS: LPIPS is a pixel-aligned distance and the renders are novel
views (azimuth sweep) of the concept, so it would penalise correct viewpoint
change; CLIP compares semantic/appearance identity, which is what "is this still
the concept asset" asks.

Model: openai/clip-vit-base-patch32 at a pinned revision (printed on every run),
fp32, on CPU (the GPU is kept free). Score per view = max(0, cosine) between
L2-normalised image embeddings, so it lies in [0, 1]. Deterministic: no
sampling, eval mode, fixed preprocessing (transformers CLIPProcessor).

Renders are TWO panels side by side (RGB on white left, normal map on black
right); only the LEFT half is scored. An RGBA concept is composited on white,
matching the renders' background. Renders are sorted by integer filename stem;
--views N takes N evenly spaced files (numpy linspace) from that order, default
all. The 'it5000-test' dirs hold 180 views, so the default is all 180.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

_model = None


def _load():
    global _model
    if _model is None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).eval().cpu()
        proc = CLIPProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        _model = (model, proc)
    return _model


def _on_white(img):
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


def _embed(images):
    import torch
    model, proc = _load()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 32):
            px = proc(images=images[i:i + 32], return_tensors="pt")["pixel_values"]
            f = model.get_image_features(pixel_values=px)
            out.append(torch.nn.functional.normalize(f, dim=-1))
    return torch.cat(out).double().numpy()


def list_renders(renders, views=None):
    d = Path(renders)
    if not d.is_dir():
        raise FileNotFoundError(f"renders directory not found: {d}")
    files = sorted((p for p in d.glob("*.png") if re.fullmatch(r"\d+", p.stem)),
                   key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"no numbered .png renders in: {d}")
    if views is not None and views < len(files):
        if views < 1:
            raise ValueError("--views must be >= 1")
        idx = np.linspace(0, len(files) - 1, views).round().astype(int)
        files = [files[i] for i in idx]
    return files


def score(concept, renders, views=None):
    if not Path(concept).is_file():
        raise FileNotFoundError(f"concept image not found: {concept}")
    files = list_renders(renders, views)
    imgs = [_on_white(Image.open(concept))]
    for p in files:
        im = Image.open(p).convert("RGB")
        imgs.append(im.crop((0, 0, im.width // 2, im.height)))
    emb = _embed(imgs)
    per_view = [float(min(1.0, max(0.0, v))) for v in emb[1:] @ emb[0]]
    return {"mean": float(np.mean(per_view)), "per_view": per_view,
            "files": [p.name for p in files], "model": MODEL_ID, "revision": MODEL_REVISION}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--concept", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--views", type=int, default=None)
    a = ap.parse_args(argv)
    try:
        r = score(a.concept, a.renders, a.views)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    pv = np.array(r["per_view"])
    print(f"model={r['model']} revision={r['revision']} device=cpu panel=left")
    print(f"views_scored={len(pv)}")
    print("per_view=" + " ".join(f"{n}:{v:.4f}" for n, v in zip(r["files"], pv)))
    print(f"per_view_min={pv.min():.4f} median={np.median(pv):.4f} max={pv.max():.4f} std={pv.std():.4f}")
    print(f"mean_similarity={r['mean']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
