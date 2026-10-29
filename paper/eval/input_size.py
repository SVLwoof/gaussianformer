"""Input size for several models on the same inputs (section exp_ablations, the footprint on keys and values): the
count rows of paper/eval/generalize.py (the first 30 development held-out objects, views 0, 4, 7, 11 at distance 1.7,
inputs pruned from the full splat to 10k, 20k and 40k Gaussians, and the stored 20k input) for every model, all on
the SAME pruned inputs, so the models' losses from 20k are paired over objects. Ground truth and metric as
generalize.py.

  python -m paper.eval.input_size --out input_size.jsonl \\
      full=checkpoints/paper/full/main/step_33000.pt values=checkpoints/paper/values/main/step_33000.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import crop, load_model, psnr
from gaussianformer.splat import prune, to_tensor
from gaussianformer.utils.cameras import orbit, to_gsplat
from paper.eval.ckpt_eval import paired_difference
from paper.eval.protocol import VIEWS, load_full, objects, rasterize
from training.dataset import load_gaussians


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="NAME=MODEL", help="Hugging Face ids, directories or .pt checkpoints")
    ap.add_argument("--data", type=Path, default=Path("data/val"))
    ap.add_argument("--full", type=Path, default=Path("data/val/full_h5s"))
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    device = torch.device("cuda")
    pipes = {k: load_model(v, device) for k, v in (m.split("=", 1) for m in a.models)}
    c2w = orbit(14, 1.7)[VIEWS]
    viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w))
    rows = []
    for scene in objects(a.objects, a.limit):
        name = f"scene_{scene:04d}"
        full = load_full(a.full / f"{name}.h5", device)
        with torch.no_grad():
            gt = np.round(rasterize(to_tensor(full).to(device), viewmats, Ks).cpu().numpy() * 255) / 255
        inputs = {"20k stored": torch.from_numpy(load_gaussians(a.data / "h5s" / f"{name}.h5")[0]).to(device)}
        inputs |= {keep: to_tensor(prune(full, keep)).to(device) for keep in (10000, 20000, 40000)}
        for value, g in inputs.items():
            with torch.no_grad():
                ras = rasterize(g, viewmats, Ks).cpu().numpy()
            row = dict(scene=scene, value=value,
                       raster=float(np.mean([psnr(*crop([ras[j], gt[j]], gt[j])) for j in range(len(VIEWS))])))
            for arm, pipe in pipes.items():
                m = np.concatenate([pipe(g, torch.from_numpy(c2w[j:j + 1]), 45.0).float().clamp(0, 1).cpu().numpy()
                                    for j in range(len(VIEWS))])
                row[arm] = float(np.mean([psnr(*crop([m[j], gt[j]], gt[j])) for j in range(len(VIEWS))]))
            rows.append(row)
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(name, flush=True)
    for value in dict.fromkeys(r["value"] for r in rows):
        sel = [r for r in rows if r["value"] == value]
        print(f"{str(value):10s} " + "  ".join(f"{k} {np.mean([r[k] for r in sel]):6.2f}" for k in (*pipes, "raster")))
    base = {r["scene"]: r for r in rows if r["value"] == 20000}
    for value in (10000, 40000):
        loss = {k: {r["scene"]: r[k] - base[r["scene"]][k] for r in rows if r["value"] == value} for k in pipes}
        names = list(pipes)
        print(f"loss from 20k at {value}: " + ", ".join(f"{k} {np.mean(list(loss[k].values())):+.2f}" for k in names))
        for k in names[1:]:
            mean, lo, hi = paired_difference(loss[k], loss[names[0]])
            print(f"  {k} minus {names[0]}: {mean:+.2f} dB, 95% interval {lo:+.2f} to {hi:+.2f}")


if __name__ == "__main__":
    main()
