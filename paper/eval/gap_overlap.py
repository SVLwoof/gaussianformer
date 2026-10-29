"""Overlap table: the error of the model and of gsplat against the number of input Gaussians that reach each pixel,
on the native-resolution crops and boxes saved by paper/eval/gap_frequency.py (the model is not run again).

Overlap = the number of the 20k input Gaussians whose footprint reaches the pixel with alpha >= 1/255, the set the
rasterizer blends there, counted without stopping at opaque ones (gsplat rasterize_to_indices_in_range with the
transmittance held at 1). Object pixels (reference above 0.02, or overlap above 0) are binned by overlap in powers of
two; per bin: the pixel share, the PSNR of the model and of gsplat, and each one's share of its error.

  python -m paper.eval.gap_overlap --data data/val --rows gap_frequency.jsonl --crops gap_crops/ --out gap_overlap.jsonl
"""
import argparse
import json
from pathlib import Path

import gsplat
import imageio.v3 as iio
import numpy as np
import torch
from gsplat.cuda._wrapper import rasterize_to_indices_in_range

from gaussianformer.utils.cameras import to_gsplat
from training.dataset import load_gaussians

BINS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 10 ** 9]  # [lo, hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/val"))
    ap.add_argument("--rows", type=Path, required=True, help="rows of paper/eval/gap_frequency.py")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    device = torch.device("cuda")

    boxes = {(r["scene"], r["view"]): r["box"] for r in map(json.loads, a.rows.read_text().splitlines())}
    acc = {k: np.zeros(len(BINS) - 1) for k in ("n", "model_se", "raster_se")}
    rows = []
    for scene in sorted({s for s, _ in boxes}):
        name = f"scene_{scene:04d}"
        views = sorted(v for s, v in boxes if s == scene)
        g, c2w, _fov = load_gaussians(a.data / "h5s" / f"{name}.h5")
        gd = torch.from_numpy(g).to(device)
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w[views]))
        with torch.no_grad():
            # unpacked (packed=False), which rasterize_to_indices_in_range takes
            _, _, meta = gsplat.rasterization(
                means=gd[:, :3], quats=gd[:, 6:10], scales=gd[:, 3:6], opacities=gd[:, 13], colors=gd[:, 10:13],
                viewmats=viewmats, Ks=Ks, width=512, height=512, sh_degree=None, eps2d=0.3, render_mode="RGB",
                near_plane=0.01, packed=False)
            C = len(views)
            _gs_ids, pix_ids, cam_ids = rasterize_to_indices_in_range(
                0, 1 << 20, torch.ones(C, 512, 512, device=device), meta["means2d"], meta["conics"],
                meta["opacities"], 512, 512, meta["tile_size"], meta["isect_offsets"], meta["flatten_ids"])
            count = torch.bincount(cam_ids.long() * 512 * 512 + pix_ids.long(), minlength=C * 512 * 512)
            count = count.view(C, 512, 512).cpu().numpy()
        for j, v in enumerate(views):
            y0, y1, x0, x1 = boxes[(scene, v)]
            cnt = count[j, y0:y1, x0:x1]
            ims = {k: iio.imread(a.crops / f"{name}_view_{v}_{k}.png")[..., :3].astype(np.float64) / 255.0
                   for k in ("reference", "model", "raster")}
            ref = ims["reference"]
            mask = (ref.mean(-1) > 0.02) | (cnt > 0)
            b = np.digitize(cnt, BINS[1:-1])
            row = {"scene": scene, "view": v, "mean_overlap": float(cnt[mask].mean()),
                   "median_overlap": float(np.median(cnt[mask]))}
            for k in ("model", "raster"):
                se = ((ims[k] - ref) ** 2).sum(-1)
                acc[f"{k}_se"] += np.bincount(b[mask], se[mask], minlength=len(BINS) - 1)
                # per-view correlation of the squared error with log overlap
                row[f"{k}_corr"] = float(np.corrcoef(np.log1p(cnt[mask]), se[mask])[0, 1]) if mask.sum() > 2 else None
            acc["n"] += np.bincount(b[mask], minlength=len(BINS) - 1)
            rows.append(row)
        if len(rows) % 200 == 0:
            print(len(rows), flush=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    print(f"{len(rows)} views; overlap per object pixel: mean {np.mean([r['mean_overlap'] for r in rows]):.1f}, "
          f"median of view medians {np.median([r['median_overlap'] for r in rows]):.0f}")
    print("overlap bin | pixel share | model PSNR | raster PSNR | gap dB | model err share | raster err share")
    n = acc["n"]
    for i in range(len(BINS) - 1):
        if n[i] == 0:
            continue
        pm, pr = (10 * np.log10(1 / (acc[f"{k}_se"][i] / n[i] / 3)) for k in ("model", "raster"))
        hi = "+" if BINS[i + 1] > 10 ** 8 else f"{BINS[i + 1] - 1}"
        print(f"{BINS[i]:>4}-{hi:<4} | {n[i] / n.sum():.3f} | {pm:6.2f} | {pr:6.2f} | {pr - pm:5.2f} | "
              f"{acc['model_se'][i] / acc['model_se'].sum():.3f} | {acc['raster_se'][i] / acc['raster_se'].sum():.3f}")
    for k in ("model", "raster"):
        c = [r[f"{k}_corr"] for r in rows if r[f"{k}_corr"] is not None]
        print(f"{k}: mean per-view correlation of squared error with log(1 + overlap) {np.mean(c):.3f}")


if __name__ == "__main__":
    main()
