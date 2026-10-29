"""Qualitative and failure figures: per object, the reference (the stored full-splat render), gsplat on the 20k input,
the model, and the absolute error of both against the reference (mean over channels, x5, clipped, an inferno-like
color map), all on evaluate.py's crop. Writes <scene>_{reference,gsplat,model,error_gsplat,error_model}.png.

The objects are given (--objects, at --view), or picked from the per-view rows of paper/eval/metrics.py: at
percentiles of the per-object model PSNR over the 4 evaluation views (--percentiles, at --view), or the --worst
objects, each at its worst of those views.

  python -m paper.eval.tiles --out figures/qualitative --objects 1149,640,225
  python -m paper.eval.tiles --out figures/qualitative --rows fresh300.jsonl --percentiles 10,50,90
  python -m paper.eval.tiles --out figures/failures --rows fresh300.jsonl --worst 4
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import crop, load_model, psnr
from gaussianformer.utils.cameras import to_gsplat
from paper.eval.protocol import VIEWS, rasterize, read_png
from training.dataset import load_gaussians

ANCHORS = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], np.float32) / 255


def colormap(e: np.ndarray) -> np.ndarray:
    x = np.clip(e, 0, 1) * (len(ANCHORS) - 1)
    i = np.minimum(x.astype(int), len(ANCHORS) - 2)
    t = (x - i)[..., None]
    return ANCHORS[i] * (1 - t) + ANCHORS[i + 1] * t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--data", type=Path, default=Path("data/val"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--objects", default=None, help="comma-separated object indices")
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--rows", type=Path, default=None, help="per-view rows of paper/eval/metrics.py")
    ap.add_argument("--percentiles", default=None, help="e.g. 10,50,90")
    ap.add_argument("--worst", type=int, default=0, help="the N objects with the lowest mean model PSNR")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    picks = [(int(s), a.view) for s in a.objects.split(",")] if a.objects else []
    if a.rows:
        by_scene = defaultdict(list)
        for line in a.rows.read_text().splitlines():
            r = json.loads(line)
            if r["view"] in VIEWS and r.get("distance", 1.7) == 1.7:  # the 4 evaluation views of the paper
                by_scene[r["scene"]].append(r)
        mean = {s: np.mean([r["model_psnr"] for r in rs]) for s, rs in by_scene.items()}
        order = sorted(mean, key=mean.get)
        if a.percentiles:  # the object at rank ceil(q n / 100) of n, counted from 1
            picks += [(order[int(np.ceil(float(q) * len(order) / 100)) - 1], a.view) for q in a.percentiles.split(",")]
        picks += [(s, min(by_scene[s], key=lambda r: r["model_psnr"])["view"]) for s in order[:a.worst]]

    pipe = load_model(a.model, device)
    for scene, view in picks:
        name = f"scene_{scene:04d}"
        g, c2w, fov = load_gaussians(a.data / "h5s" / f"{name}.h5")
        gt = read_png(a.data / "renders" / f"{name}_view_{view}.png")
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w[[view]]))
        with torch.no_grad():
            raster = rasterize(torch.from_numpy(g).to(device), viewmats, Ks)[0].cpu().numpy()
        model = pipe(torch.from_numpy(g), torch.from_numpy(c2w[[view]]),
                     torch.from_numpy(fov[[view]]))[0].float().clamp(0, 1).cpu().numpy()
        c_gt, c_raster, c_model = crop([gt, raster, model], gt)
        tiles = {"reference": c_gt, "gsplat": c_raster, "model": c_model,
                 "error_model": colormap(np.abs(c_model - c_gt).mean(-1) * 5),
                 "error_gsplat": colormap(np.abs(c_raster - c_gt).mean(-1) * 5)}
        for key, im in tiles.items():
            Image.fromarray((im * 255).round().astype(np.uint8)).save(a.out / f"{scene:04d}_{key}.png")
        print(f"{scene} view {view}: model {psnr(c_model, c_gt):.2f} dB, gsplat input {psnr(c_raster, c_gt):.2f} dB",
              flush=True)


if __name__ == "__main__":
    main()
