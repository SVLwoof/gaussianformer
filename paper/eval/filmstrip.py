"""Camera path figure: every 12th frame of the camera path (paper/eval/camera_path.py) around one held-out object,
the reference and the model, cut to one square box around the object over all the shown frames (12 px margin).

  python -m paper.eval.filmstrip --data data/val --object 23 --out figures/camera_path/
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import crop, load_model, psnr
from paper.eval.camera_path import FRAMES, render_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and full_h5s/")
    ap.add_argument("--object", type=int, default=23)
    ap.add_argument("--every", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    gt, _, model = render_path(load_model(a.model, device), a.data, a.object, device)
    frames = list(range(0, FRAMES, a.every))
    ys, xs = np.where(np.stack([gt[i] for i in frames]).mean(-1).max(0) > 0.02)
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + 12
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    box = (cx - half, cy - half, cx + half, cy + half)
    for i in frames:
        for key, im in (("reference", gt[i]), ("model", model[i])):
            Image.fromarray((im * 255).round().astype(np.uint8)).crop(box).save(a.out / f"f{i:02d}_{key}.png")
        print(f"frame {i}: model {psnr(*crop([model[i], gt[i]], gt[i])[::-1]):.2f} dB", flush=True)


if __name__ == "__main__":
    main()
