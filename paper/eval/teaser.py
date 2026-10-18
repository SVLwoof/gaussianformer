"""Teaser figure: held-out objects rendered by the model next to gsplat of the full splat (the reference), from orbit
views 0, 2, 5, 9 and 12 at distance 1.3 (inside the training range, not a training distance). Writes
s<scene>_v<view>_{model,gt}.png and scores.json (PSNR on evaluate.py's crop) for every candidate, and the figure
tiles <scene>_{model,reference}.png of the picks: a square box around the reference's object with a 14 px margin,
resized to 512 px. The defaults are the paper's 50 candidates, picked by eye from the 300 (large, detailed, no
recognizable characters), and its six picks. Needs <data>/full_h5s (paper/data/full_splats.py).

  python -m paper.eval.teaser --data data/val --out figures/teaser/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import crop, load_model, psnr
from gaussianformer.splat import to_tensor
from gaussianformer.utils.cameras import orbit, to_gsplat
from paper.eval.protocol import load_full, rasterize
from training.dataset import load_gaussians

CANDIDATES = ("99,72,106,144,244,405,485,1022,820,954,921,874,1004,1545,1634,1648,1622,1837,1847,1855,1294,1915,1989,"
              "1759,1529,1734,1944,717,739,676,23,31,43,206,289,403,476,482,1035,1392,1472,1280,1263,1357,704,705,631,"
              "884,881,628")
PICKS = "99:0,244:0,1545:0,1392:5,1022:0,631:5"
VIEWS = [0, 2, 5, 9, 12]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and full_h5s/")
    ap.add_argument("--objects", default=CANDIDATES, help="comma-separated object indices")
    ap.add_argument("--picks", default=PICKS, help="object:view pairs for the figure")
    ap.add_argument("--radius", type=float, default=1.3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    pipe = load_model(a.model, device)
    c2w = orbit(14, a.radius)[VIEWS]
    viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w))
    picks = [tuple(int(x) for x in p.split(":")) for p in a.picks.split(",")]
    scenes = list(dict.fromkeys([int(s) for s in a.objects.split(",")] + [s for s, _ in picks]))
    scores = {}
    for scene in scenes:
        name = f"scene_{scene:04d}"
        with torch.no_grad():
            gt = rasterize(to_tensor(load_full(a.data / "full_h5s" / f"{name}.h5", device)).to(device),
                           viewmats, Ks).cpu().numpy()
        inputs = torch.from_numpy(load_gaussians(a.data / "h5s" / f"{name}.h5")[0])
        model = pipe(inputs, torch.from_numpy(c2w), 45.0).float().clamp(0, 1).cpu().numpy()
        for j, v in enumerate(VIEWS):
            c_gt, c_model = crop([gt[j], model[j]], gt[j])
            scores[f"{scene}_{v}"] = psnr(c_model, c_gt)
            for key, im in (("model", model[j]), ("gt", gt[j])):
                Image.fromarray((im * 255).round().astype(np.uint8)).save(a.out / f"s{scene:04d}_v{v}_{key}.png")
        print(name, [round(scores[f"{scene}_{v}"], 1) for v in VIEWS], flush=True)
    (a.out / "scores.json").write_text(json.dumps(scores))

    for scene, v in picks:
        ims = {key: Image.open(a.out / f"s{scene:04d}_v{v}_{key}.png") for key in ("model", "gt")}
        ys, xs = np.where(np.asarray(ims["gt"], np.float32).mean(-1) / 255 > 0.02)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + 14
        for key, name in (("model", "model"), ("gt", "reference")):
            ims[key].crop((cx - half, cy - half, cx + half, cy + half)).resize((512, 512), Image.LANCZOS).save(
                a.out / f"{scene:04d}_{name}.png")
        print(f"pick {scene} view {v}: {scores[f'{scene}_{v}']:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
