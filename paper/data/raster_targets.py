"""Training targets of the raster-target arm, which learns to reproduce its own input: gsplat of each object's pruned
20k-Gaussian input at its training cameras, with the names, format and rasterizer settings of the ground truth
(data/prepare.py, 8-bit PNG). <out>/h5s links to the inputs, so <out> is a training directory for training/train.py.
Resumable.

  python -m paper.data.raster_targets --data data/ablations/n1000 --out data/ablations/raster_target
"""
import argparse
import os
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from gaussianformer.utils.cameras import to_gsplat
from paper.eval.protocol import rasterize
from training.dataset import load_gaussians


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="training directory with h5s/")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    (a.out / "renders").mkdir(parents=True, exist_ok=True)
    if not (a.out / "h5s").exists():
        os.symlink((a.data / "h5s").resolve(), a.out / "h5s")
    device = torch.device("cuda")
    files = sorted((a.data / "h5s").glob("scene_*.h5"))
    for n, h5 in enumerate(files):
        g, c2w, fov = load_gaussians(h5)
        if (a.out / "renders" / f"{h5.stem}_view_{len(c2w) - 1}.png").exists():
            continue  # done in an earlier run
        assert np.allclose(fov, 45.0), h5
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w))
        with torch.no_grad():
            img = rasterize(torch.from_numpy(g).to(device), viewmats, Ks).cpu().numpy()
        for v in range(len(c2w)):
            iio.imwrite(a.out / "renders" / f"{h5.stem}_view_{v}.png", (img[v] * 255).astype(np.uint8),
                        compress_level=9)
        if n % 100 == 0:
            print(n, h5.stem, flush=True)
    print(f"done: {len(files)} objects")


if __name__ == "__main__":
    main()
