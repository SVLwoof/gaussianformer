"""Stage ablation table: held-out PSNR and LPIPS of 256 px checkpoints (paper/ablations/stages.sh). The model renders
at 256 px, the reference is the 512 px ground truth downsampled as in training (bilinear with antialiasing), and
evaluate.py's crop and metrics run at 256 px. gsplat on the input is printed too, but it is rendered without
antialiasing and so is no meaningful bar at this resolution.

  python -m paper.eval.stage_eval --out stages.jsonl two_stage=checkpoints/paper/stages/two_stage/step_45000.pt \\
      joint=checkpoints/paper/stages/joint/step_50000.pt
"""
import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F

from evaluate import crop, load_model, psnr
from gaussianformer.utils.cameras import to_gsplat
from paper.eval.protocol import VIEWS, chw, objects, rasterize, read_png
from training.dataset import load_gaussians


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="+", metavar="NAME=CHECKPOINT")
    ap.add_argument("--data", type=Path, default=Path("data/val"))
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--out", type=Path, default=None, help="JSONL of per-view rows")
    a = ap.parse_args()
    device = torch.device("cuda")
    res = a.resolution
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    for arg in a.arms:
        arm, ckpt = arg.split("=", 1)
        pipe = load_model(ckpt, device)
        for scene in objects(a.objects, a.limit):
            name = f"scene_{scene:04d}"
            g, c2w, fov = load_gaussians(a.data / "h5s" / f"{name}.h5")
            viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w[VIEWS], resolution=res))
            with torch.no_grad():
                raster = rasterize(torch.from_numpy(g).to(device), viewmats, Ks, res).cpu().numpy()
                model = pipe(torch.from_numpy(g), torch.from_numpy(c2w[VIEWS]), torch.from_numpy(fov[VIEWS]),
                             resolution=res).float().clamp(0, 1).cpu().numpy()
            for j, v in enumerate(VIEWS):
                gt = torch.from_numpy(read_png(a.data / "renders" / f"{name}_view_{v}.png"))
                gt = F.interpolate(gt.permute(2, 0, 1)[None], size=(res, res), mode="bilinear", align_corners=False,
                                   antialias=True)[0].permute(1, 2, 0).numpy()
                c_gt, c_raster, c_model = crop([gt, raster[j], model[j]], gt)
                with torch.no_grad():
                    lp = lpips_fn(chw(c_model, device) * 2 - 1, chw(c_gt, device) * 2 - 1).item()
                rows.append({"arm": arm, "scene": scene, "view": v, "psnr": psnr(c_model, c_gt), "lpips": lp,
                             "raster_psnr": psnr(c_raster, c_gt)})
        sel = [r for r in rows if r["arm"] == arm]
        print(f"{arm}: PSNR {np.mean([r['psnr'] for r in sel]):.2f}  LPIPS {np.mean([r['lpips'] for r in sel]):.4f}  "
              f"(gsplat on input {np.mean([r['raster_psnr'] for r in sel]):.2f})  {ckpt}", flush=True)
        del pipe
        torch.cuda.empty_cache()
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
