"""Teaser figure: held-out objects rendered by the model next to gsplat of the full splat (the reference), from orbit
views 0, 2, 5, 9 and 12 at distance 1.3 (inside the training range, not a training distance). Writes
s<scene>_v<view>_{model,gt}.png and scores.json (PSNR on evaluate.py's crop) for every candidate, and the figure
tiles <scene>_{model,reference}.png of the picks: evaluate.py's crop of the reference, and for --zoom the 96 x 96
window of its tile with the most reference detail (Sobel energy), upscaled 3x (<scene>_zoom_{model,reference}.png). The defaults are the paper's 50 candidates, picked by eye from the 300 (large, detailed, no
recognizable characters), and its six picks. Needs <data>/full_h5s (paper/data/full_splats.py).

  python -m paper.eval.teaser --data data/val --out figures/teaser/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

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
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and full_h5s/")
    ap.add_argument("--objects", default=CANDIDATES, help="comma-separated object indices")
    ap.add_argument("--picks", default=PICKS, help="object:view pairs for the figure")
    ap.add_argument("--radius", type=float, default=1.3)
    ap.add_argument("--zoom", type=int, default=631, help="pick with a zoomed close-up")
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

    for scene, v in picks:  # the evaluation crop of the reference, resized to 512 px
        ims = {key: np.asarray(Image.open(a.out / f"s{scene:04d}_v{v}_{key}.png"), np.float32) / 255
               for key in ("model", "gt")}
        tiles = dict(zip(("model", "reference"), crop([ims["model"], ims["gt"]], ims["gt"]), strict=True))
        for key, im in tiles.items():
            Image.fromarray((im * 255).round().astype(np.uint8)).save(a.out / f"{scene:04d}_{key}.png")
        print(f"pick {scene} view {v}: {scores[f'{scene}_{v}']:.2f} dB", flush=True)
        if scene == a.zoom:  # the 96 x 96 window with the most reference detail, upscaled 3x
            gray = tiles["reference"].mean(-1)
            energy = ndimage.uniform_filter(np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)) ** 2, 96)[48:-48, 48:-48]
            y, x = np.unravel_index(np.argmax(energy), energy.shape)
            for key, im in tiles.items():
                zoom = np.repeat(np.repeat(im[y:y + 96, x:x + 96], 3, 0), 3, 1)
                Image.fromarray((zoom * 255).round().astype(np.uint8)).save(a.out / f"{scene:04d}_zoom_{key}.png")
            print(f"zoom of {scene}: rows {y}, columns {x}, PSNR "
                  f"{psnr(tiles['model'][y:y + 96, x:x + 96], tiles['reference'][y:y + 96, x:x + 96]):.2f} dB")

if __name__ == "__main__":
    main()
