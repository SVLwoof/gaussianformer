"""Cost table: parameter counts; time and peak memory per call of the model for 1, 4 and 14 views; gsplat time on
the same 20k input and on the full splat; the time spent in the scene encoder and the view decoder (forward hooks
with GPU synchronization, which add a few ms). Median over the first 10 held-out objects, 512 px, bf16, after 3
warm-up calls (10 timed calls for the model, 50 for gsplat). Needs <data>/full_h5s (paper/data/full_splats.py).

  python -m paper.eval.cost --data data/val
"""
import argparse
import statistics
import time
from pathlib import Path

import gsplat
import torch

from evaluate import load_model
from gaussianformer.splat import to_tensor
from gaussianformer.utils.cameras import to_gsplat
from paper.eval.protocol import load_full, objects, rasterize
from training.dataset import load_gaussians


def timed(fn, n: int = 10) -> float:
    """Milliseconds per call after 3 warm-up calls."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and full_h5s/")
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--limit", type=int, default=10)
    a = ap.parse_args()
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| gsplat", gsplat.__version__)
    pipe = load_model(a.model, device)
    print(f"parameters: {sum(p.numel() for p in pipe.model.parameters()) / 1e6:.2f} M")
    for name, child in pipe.model.named_children():
        n = sum(p.numel() for p in child.parameters())
        if n:
            print(f"  {name}: {n / 1e6:.2f} M")

    scenes = objects(a.objects, a.limit)
    rows = {}
    for scene in scenes:
        name = f"scene_{scene:04d}"
        g20, c2w, fov = (torch.from_numpy(x).to(device) for x in load_gaussians(a.data / "h5s" / f"{name}.h5"))
        full = to_tensor(load_full(a.data / "full_h5s" / f"{name}.h5", device)).to(device)
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w.cpu().numpy()))
        for v in (1, 4, 14):
            torch.cuda.reset_peak_memory_stats()
            rows.setdefault(f"model {v} views (ms/call)", []).append(timed(lambda: pipe(g20, c2w[:v], fov[:v])))
            rows.setdefault(f"model {v} views (peak GB)", []).append(torch.cuda.max_memory_allocated() / 2**30)
            with torch.no_grad():
                rows.setdefault(f"raster 20k {v} views (ms/call)", []).append(
                    timed(lambda: rasterize(g20, viewmats[:v], Ks[:v], clamp=False), 50))
                rows.setdefault(f"raster full ({len(full)}) {v} views (ms/call)", []).append(
                    timed(lambda: rasterize(full, viewmats[:v], Ks[:v], clamp=False), 50))
        print(name, "done", flush=True)
    for k, v in rows.items():
        print(f"{k:42s} median {statistics.median(v):8.2f}  min {min(v):8.2f}  max {max(v):8.2f}")

    # Time per stage: the scene encoder runs once per object, the view decoder once per chunk of views.
    spent = {}
    for name, module in (("scene encoder", pipe.model.transformer), ("view decoder", pipe.model.view_transformer)):
        def pre(module, args, name=name):
            torch.cuda.synchronize()
            spent[name + "_t0"] = time.time()

        def post(module, args, output, name=name):
            torch.cuda.synchronize()
            spent[name] = spent.get(name, 0.0) + time.time() - spent[name + "_t0"]
        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)
    timing = {}
    for scene in scenes:
        g, c2w, fov = (torch.from_numpy(x).to(device) for x in load_gaussians(a.data / "h5s" / f"scene_{scene:04d}.h5"))
        for v in (1, 14):
            for _ in range(3):
                pipe(g, c2w[:v], fov[:v])
            spent.clear()
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(10):
                pipe(g, c2w[:v], fov[:v])
            torch.cuda.synchronize()
            timing.setdefault((v, "whole call"), []).append((time.time() - t) / 10 * 1e3)
            for name in ("scene encoder", "view decoder"):
                timing.setdefault((v, name), []).append(spent[name] / 10 * 1e3)
    for (v, name), values in timing.items():
        print(f"{v:2d} views  {name:14s} median {statistics.median(values):8.1f} ms")


if __name__ == "__main__":
    main()
