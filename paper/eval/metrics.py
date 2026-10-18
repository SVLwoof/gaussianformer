"""Main table: PSNR, SSIM and LPIPS in three pairings, model vs the unpruned render (the target), gsplat on the
pruned 20k input vs the unpruned render, and model vs gsplat on its input (what the input encodes). Views 0, 4, 7, 11
at distance 1.7, every metric on evaluate.py's bounding-box crop. SSIM is the 3DGS definition (11 x 11 Gaussian
window, sigma 1.5, `gaussianformer.splat.ssim`), LPIPS uses AlexNet.

  python -m paper.eval.metrics --data data/val --objects data/splits/heldout300.json --out heldout300.jsonl
  python -m paper.eval.metrics --data data/train --objects data/splits/train300.json --out train300.jsonl
"""
import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch

from evaluate import crop, load_model, psnr
from gaussianformer.pipelines.rendering_pipeline import GaussianFormerRenderingPipeline
from gaussianformer.splat import ssim
from gaussianformer.utils.cameras import to_gsplat
from paper.eval.protocol import VIEWS, chw, objects, rasterize, read_png
from training.dataset import load_gaussians

PAIRINGS = ("model", "raster", "model_vs_raster")


def evaluate_objects(pipe: GaussianFormerRenderingPipeline, data: Path, scenes: list[int], device) -> list[dict]:
    """Per-view rows: <pairing>_{psnr,ssim,lpips}, and the share of pixels where the model is closer to the
    unpruned render than gsplat on the input is."""
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    for scene in scenes:
        name = f"scene_{scene:04d}"
        g, c2w, fov = load_gaussians(data / "h5s" / f"{name}.h5")
        gt_all = [read_png(data / "renders" / f"{name}_view_{v}.png") for v in VIEWS]
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w[VIEWS]))
        with torch.no_grad():
            raster = rasterize(torch.from_numpy(g).to(device), viewmats, Ks).cpu().numpy()
        model = pipe(torch.from_numpy(g), torch.from_numpy(c2w[VIEWS]),
                     torch.from_numpy(fov[VIEWS])).float().clamp(0, 1).cpu().numpy()
        for j, v in enumerate(VIEWS):
            c_gt, c_raster, c_model = crop([gt_all[j], raster[j], model[j]], gt_all[j])
            row = dict(scene=scene, view=v)
            with torch.no_grad():
                for key, im, ref in (("model", c_model, c_gt), ("raster", c_raster, c_gt),
                                     ("model_vs_raster", c_model, c_raster)):
                    row[f"{key}_psnr"] = psnr(im, ref)
                    row[f"{key}_ssim"] = ssim(chw(im, device), chw(ref, device)).item()
                    row[f"{key}_lpips"] = lpips_fn(chw(im, device) * 2 - 1, chw(ref, device) * 2 - 1).item()
            row["model_closer_frac"] = float((((c_model - c_gt) ** 2).sum(-1) < ((c_raster - c_gt) ** 2).sum(-1)).mean())
            rows.append(row)
        if len(rows) % 200 == 0:
            print(len(rows) // len(VIEWS), "objects", flush=True)
    return rows


def summarize(rows: list[dict]) -> None:
    print(f"{len(rows)} views of {len({r['scene'] for r in rows})} objects")
    for key in PAIRINGS:
        print(f"  {key:16s} PSNR {np.mean([r[key + '_psnr'] for r in rows]):.2f}  "
              f"SSIM {np.mean([r[key + '_ssim'] for r in rows]):.4f}  "
              f"LPIPS {np.mean([r[key + '_lpips'] for r in rows]):.4f}")
    print(f"  views where the model beats the rasterized input (PSNR vs unpruned): "
          f"{sum(r['model_psnr'] > r['raster_psnr'] for r in rows)}/{len(rows)}")
    print(f"  pixels where the model is closer to the unpruned render than the rasterized input: "
          f"{np.mean([r['model_closer_frac'] for r in rows]):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer", help="Hugging Face id, directory or .pt checkpoint")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and renders/")
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects")
    ap.add_argument("--out", type=Path, default=None, help="JSONL of per-view rows")
    a = ap.parse_args()
    device = torch.device("cuda")
    rows = evaluate_objects(load_model(a.model, device), a.data, objects(a.objects, a.limit), device)
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summarize(rows)


if __name__ == "__main__":
    main()
