"""Generalization table: one factor changes at a time from the training setup (20k Gaussians, camera distance 1.7,
512 px, 45 degree field of view), on the first 30 held-out objects, 4 views (the angles of views 0, 4, 7, 11):

  count       the full splat pruned to 5k / 10k / 20k / 40k Gaussians with the released tooling
              (`gaussianformer.splat.prune`, recovery on); "20k stored" is the evaluation set's own input
  distance    0.9, 1.15, 2.45, 3.2 (training range 1.15 to 2.45)
  resolution  256, 1024 px
  fov         35 to 60 degrees with the distance scaled so the object fills the frame as at 45 degrees and 1.7
              ("fov, same size"), and 35 and 55 degrees at distance 1.7 ("fov, distance 1.7")

The reference is gsplat of the full splat at the same cameras, quantized to 8 bits as the stored targets are. PSNR on
evaluate.py's crop, for the model and for gsplat on the same input. Needs <data>/full_h5s (paper/data/full_splats.py).

  python -m paper.eval.generalize --data data/val --out generalize.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import crop, load_model, psnr
from gaussianformer.splat import prune, to_tensor
from gaussianformer.utils.cameras import orbit, to_gsplat
from paper.eval.protocol import VIEWS, load_full, objects, rasterize
from training.dataset import load_gaussians

FACTORS = ("count", "distance", "resolution", "fov")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and full_h5s/")
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--limit", type=int, default=30, help="the first N objects")
    ap.add_argument("--factors", default=",".join(FACTORS), help=f"subset of {','.join(FACTORS)}")
    ap.add_argument("--counts", default="5000,10000,20000,40000")
    ap.add_argument("--out", type=Path, default=None, help="JSONL of per-object rows")
    a = ap.parse_args()
    device = torch.device("cuda")
    pipe = load_model(a.model, device)
    factors = a.factors.split(",")

    @torch.no_grad()
    def raster(g: torch.Tensor, c2w: np.ndarray, resolution: int, fov: float) -> np.ndarray:
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w, fov=fov, resolution=resolution))
        return rasterize(g, viewmats, Ks, resolution).cpu().numpy()

    def score(inputs: torch.Tensor, full: torch.Tensor, distance: float, resolution: int, fov: float) -> dict:
        c2w = orbit(14, distance)[VIEWS]
        gt = np.round(raster(full, c2w, resolution, fov) * 255) / 255
        from_input = raster(inputs, c2w, resolution, fov)
        try:  # one view per call: at 1024 px the decoder head's upsampling of several views exceeds a tensor-size limit
            model = np.concatenate([pipe(inputs, torch.from_numpy(c2w[j:j + 1]), fov, resolution=resolution)
                                    .float().clamp(0, 1).cpu().numpy() for j in range(len(VIEWS))])
        except (torch.OutOfMemoryError, RuntimeError) as e:
            print("  failed:", str(e)[:120], flush=True)
            torch.cuda.empty_cache()
            return dict(model=None, raster=None)
        pairs = [crop([gt[j], model[j], from_input[j]], gt[j]) for j in range(len(VIEWS))]
        return dict(model=float(np.mean([psnr(m, g) for g, m, _ in pairs])),
                    raster=float(np.mean([psnr(r, g) for g, _, r in pairs])))

    rows = []
    for scene in objects(a.objects, a.limit):
        name = f"scene_{scene:04d}"
        full = load_full(a.data / "full_h5s" / f"{name}.h5", device)
        full_t = to_tensor(full).to(device)
        stored = torch.from_numpy(load_gaussians(a.data / "h5s" / f"{name}.h5")[0]).to(device)
        start = len(rows)

        def add(factor, value, inputs, distance=1.7, resolution=512, fov=45.0):
            rows.append(dict(scene=scene, factor=factor, value=value,
                             **score(inputs, full_t, distance, resolution, fov)))

        if "count" in factors:
            add("count", "20k stored", stored)
            for keep in [int(k) for k in a.counts.split(",")]:
                add("count", keep, to_tensor(prune(full, keep)).to(device))
        if "distance" in factors:
            for distance in (0.9, 1.15, 2.45, 3.2):
                add("distance", distance, stored, distance=distance)
        if "resolution" in factors:
            for resolution in (256, 1024):
                add("resolution", resolution, stored, resolution=resolution)
        if "fov" in factors:
            for fov in (35.0, 40.0, 45.0, 50.0, 55.0, 60.0):
                d = 1.7 * np.tan(np.radians(22.5)) / np.tan(np.radians(fov / 2))
                add("fov, same size", fov, stored, distance=float(d), fov=fov)
            for fov in (35.0, 55.0):
                add("fov, distance 1.7", fov, stored, fov=fov)
        if a.out:
            a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(name, " ".join(f"{r['factor']}={r['value']}:{r['model'] if r['model'] is None else round(r['model'], 1)}"
                             for r in rows[start:]), flush=True)

    print(f"\n{len({r['scene'] for r in rows})} objects (the training setup, 20k stored at 1.7 and 512 px, is "
          "the 'count 20k stored' row)")
    for key in dict.fromkeys((r["factor"], r["value"]) for r in rows):
        sel = [r for r in rows if (r["factor"], r["value"]) == key and r["model"] is not None]
        if sel:
            print(f"{key[0]:18s} {str(key[1]):10s} model {np.mean([r['model'] for r in sel]):6.2f}  "
                  f"rasterized input {np.mean([r['raster'] for r in sel]):6.2f}  (n={len(sel)})")
        else:
            print(f"{key[0]:18s} {str(key[1]):10s} failed")


if __name__ == "__main__":
    main()
