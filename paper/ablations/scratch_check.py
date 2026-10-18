"""Stage ablation, the from-scratch arms: is the output a constant image, and how far did the weights move from the
initialization? Renders two views of one held-out object at 256 px with each checkpoint and prints pixel statistics
of the raw output (log space) and the largest difference between the two views; then, per checkpoint, the relative
change of all weights from --init (norm of the difference over the norm of the initialization) and the smallest and
largest relative change of one weight matrix.

  python -m paper.ablations.scratch_check --init checkpoints/paper/stages/scratch_init.pt \\
      scratch=checkpoints/paper/stages/scratch/step_50000.pt \\
      scratch_lr=checkpoints/paper/stages/scratch_lr/step_50000.pt \\
      two_stage=checkpoints/paper/stages/two_stage/step_45000.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import load_model
from training.dataset import load_gaussians


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="+", metavar="NAME=CHECKPOINT")
    ap.add_argument("--init", type=Path, required=True, help="the arms' initialization (scratch_init.py)")
    ap.add_argument("--h5", type=Path, default=Path("data/val/h5s/scene_0007.h5"))
    a = ap.parse_args()
    device = torch.device("cuda")
    g, c2w, fov = load_gaussians(a.h5)
    init = torch.load(a.init, map_location="cpu", weights_only=True)["model_state_dict"]
    outs = {}
    for arg in a.arms:
        arm, ckpt = arg.split("=", 1)
        pipe = load_model(ckpt, device)
        raw = pipe(torch.from_numpy(g), torch.from_numpy(c2w[[0, 4]]), torch.from_numpy(fov[[0, 4]]),
                   resolution=256).float().cpu().numpy()
        outs[arm] = raw
        print(f"{arm}: min {raw.min():.4f} max {raw.max():.4f} mean {raw.mean():.4f} std over pixels {raw.std():.4f} "
              f"view 0 vs view 4 max diff {np.abs(raw[0] - raw[1]).max():.4f}", flush=True)
        sd = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)["model_state_dict"]
        if sd.keys() != init.keys() or any(sd[k].shape != init[k].shape for k in init):
            continue  # not trained from this initialization
        num = den = 0.0
        per_matrix = []
        for k, w0 in init.items():
            if not w0.is_floating_point() or k.endswith(".freqs"):
                continue
            d, n = (sd[k].float() - w0.float()).norm().item(), w0.float().norm().item()
            num, den = num + d ** 2, den + n ** 2
            if w0.dim() >= 2 and n > 0:
                per_matrix.append(d / n)
        print(f"  weights moved from the initialization: {np.sqrt(num / den):.1%} of their norm; one weight matrix "
              f"between {min(per_matrix):.1%} and {max(per_matrix):.1%}", flush=True)
        del pipe
    names = list(outs)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            print(f"outputs of {x} and {y} identical: {np.array_equal(outs[x], outs[y])}")


if __name__ == "__main__":
    main()
