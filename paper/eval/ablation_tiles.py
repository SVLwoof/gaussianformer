"""Ablation renders figure (fig:ablation_renders): every model on objects of the qualitative figure (the fresh
held-out objects 1149, 640 and 225, view 0), on the evaluation crop, plus a close-up: the 128 x 128 window of the
512 px crop with the most reference detail (Sobel energy), the same window for every model, upscaled 4x (nearest).
Writes <out>/<name>/<scene>_{model,error,model_closeup}.png, the reference tiles <out>/<scene>_reference*.png and
<out>/psnr.json.

  python -m paper.eval.ablation_tiles --out figures/ablations final=shahafvl/gaussianformer \\
      full_no_footprint=shahafvl/gaussianformer-v21 harness_all=checkpoints/paper/full/main/step_33000.pt ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from evaluate import crop, load_model, psnr
from paper.eval.protocol import read_png
from paper.eval.tiles import colormap
from training.dataset import load_gaussians


def closeup_box(ref: np.ndarray) -> tuple[int, int]:
    """Top-left corner of the 128 x 128 window with the most Sobel energy of the gray reference."""
    g = ref.mean(-1)
    energy = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1)) ** 2
    s = ndimage.uniform_filter(energy, 128)[64:-64, 64:-64]
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return int(y), int(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="NAME=MODEL", help="Hugging Face ids, directories or .pt checkpoints")
    ap.add_argument("--data", type=Path, default=Path("data/val"))
    ap.add_argument("--objects", default="1149,640,225")
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    save = lambda im, path: Image.fromarray((np.clip(im, 0, 1) * 255).round().astype(np.uint8)).save(path)
    zoom = lambda im, y, x: np.repeat(np.repeat(im[y:y + 128, x:x + 128], 4, 0), 4, 1)
    data = {}
    for scene in map(int, a.objects.split(",")):
        g, c2w, fov = load_gaussians(a.data / "h5s" / f"scene_{scene:04d}.h5")
        data[scene] = g, c2w, fov, read_png(a.data / "renders" / f"scene_{scene:04d}_view_{a.view}.png")
    table = {}
    for name, model in (m.split("=", 1) for m in a.models):
        pipe = load_model(model, device)
        (a.out / name).mkdir(exist_ok=True)
        for scene, (g, c2w, fov, gt) in data.items():
            image = pipe(torch.from_numpy(g), torch.from_numpy(c2w[[a.view]]), torch.from_numpy(fov[[a.view]]))[0]
            c_gt, c_model = crop([gt, image.float().clamp(0, 1).cpu().numpy()], gt)
            y, x = closeup_box(c_gt)
            save(c_model, a.out / name / f"{scene:04d}_model.png")
            save(colormap(np.abs(c_model - c_gt).mean(-1) * 5), a.out / name / f"{scene:04d}_error.png")
            save(zoom(c_model, y, x), a.out / name / f"{scene:04d}_model_closeup.png")
            save(c_gt, a.out / f"{scene:04d}_reference.png")
            save(zoom(c_gt, y, x), a.out / f"{scene:04d}_reference_closeup.png")
            table[f"{name}/{scene}"] = psnr(c_model, c_gt)
            print(name, scene, f"{table[f'{name}/{scene}']:.2f} dB, close-up box {y},{x}", flush=True)
        del pipe
        torch.cuda.empty_cache()
    (a.out / "psnr.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
