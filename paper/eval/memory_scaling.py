"""Memory scaling table: time and peak GPU memory for one 512 px view, of the model and of gsplat, as the input grows
from 20k to 640k Gaussians. Input: a region of a real capture (the paper uses the Mip-NeRF 360 garden, half-size 3.0
at (0, -0.5, 0), 1,661,253 Gaussians), cut as in paper/real/real_scene.py and pruned by the importance score without
the fine-tune, which does not change time or memory. The model's peak includes its weights, gsplat's excludes the
input.

  python -m paper.eval.memory_scaling --ply data/mipnerf360/garden_splat/splat.ply
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import load_model
from gaussianformer.splat import prune, read_ply, to_tensor
from gaussianformer.utils.cameras import orbit, to_gsplat
from paper.eval.protocol import rasterize
from paper.real.real_scene import cut_region


def measure(fn, n: int = 3) -> tuple[float, float, float]:
    """ms per call, peak GB above the memory in use before the calls, absolute peak GB (one warm-up call)."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return (time.time() - t) / n * 1e3, (peak - base) / 2**30, peak / 2**30


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--center", default="0,-0.5,0")
    ap.add_argument("--half", type=float, default=3.0)
    ap.add_argument("--keeps", default="20000,40000,80000,160000,320000,640000")
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    a = ap.parse_args()
    device = torch.device("cuda")
    full = cut_region(read_ply(a.ply), np.array([float(x) for x in a.center.split(",")], np.float32), a.half, "y")
    full = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in full.items()}
    print("region", len(full["means"]), flush=True)
    pipe = load_model(a.model, device)
    c2w = orbit(14, 1.7)[:1]
    viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w))

    print(f"{'N':>8} {'model ms':>10} {'model GB (peak, incl. weights)':>32} {'gsplat ms':>10} {'gsplat GB (peak)':>18}")
    for keep in [int(k) for k in a.keeps.split(",")]:
        x = to_tensor(prune(full, keep, recovery=False)).to(device)
        try:
            mt, _, mp = measure(lambda: pipe(x, torch.from_numpy(c2w), 45.0), n=2)
        except torch.OutOfMemoryError:
            mt = mp = float("nan")
            torch.cuda.empty_cache()
        with torch.no_grad():
            rt, rd, _ = measure(lambda: rasterize(x, viewmats, Ks, clamp=False), n=20)
        print(f"{len(x):>8} {mt:>10.1f} {mp:>32.2f} {rt:>10.2f} {rd:>18.3f}", flush=True)
        x = None  # free the input before the next prune


if __name__ == "__main__":
    main()
