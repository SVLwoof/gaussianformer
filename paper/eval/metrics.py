"""Main table: the model and gsplat on the pruned 20k input against the unpruned render, on all 28 training views of
each object (14 at distance 1.7, 7 each at 1.15 and 2.45). Per view: PSNR, SSIM and LPIPS on evaluate.py's crop,
masked PSNR over the object's pixels (opacity of the full splat above 0.5) on the whole image, and the model against
gsplat on its own input (that rasterization quantized to 8 bits like the targets, its own crop). SSIM is the 3DGS
definition (`gaussianformer.splat.ssim`), LPIPS uses AlexNet. Masked PSNR needs the full splats (--full); without
them it is left out, as for the training objects.

  python -m paper.eval.metrics --objects paper/splits/fresh300.json --full data/val/full_h5s --out fresh300.jsonl
  python -m paper.eval.metrics --objects data/splits/heldout300.json --full data/val/full_h5s --out heldout300.jsonl
  python -m paper.eval.metrics --data data/train --objects data/splits/train300.json --out train300.jsonl

With --shard i/n, each of n runs takes every n-th object; concatenate their rows before reading them.
"""
import argparse
import json
from pathlib import Path

import gsplat
import lpips
import numpy as np
import torch

from evaluate import crop, load_model, psnr
from gaussianformer.splat import ssim
from gaussianformer.utils.cameras import DISTANCES, to_gsplat
from paper.eval.protocol import VIEWS, chw, load_full, objects, read_png
from training.dataset import load_gaussians

DISTANCE = [r for r, n in DISTANCES for _ in range(n)]


@torch.no_grad()
def rasterize_alpha(g: torch.Tensor, viewmats: torch.Tensor, Ks: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """gsplat with the ground truth's settings -> RGB [V, H, W, 3] clamped to [0, 1] and alpha [V, H, W]."""
    rgb, alpha, _ = gsplat.rasterization(
        means=g[:, :3], quats=g[:, 6:10], scales=g[:, 3:6], opacities=g[:, 13], colors=g[:, 10:13],
        viewmats=viewmats, Ks=Ks, width=512, height=512, sh_degree=None, eps2d=0.3, render_mode="RGB",
        near_plane=0.01, packed=True)
    return rgb.clamp(0, 1).cpu().numpy(), alpha[..., 0].cpu().numpy()


def render_model(pipe, g: np.ndarray, c2w: np.ndarray, fov: np.ndarray, chunk: int = 7) -> np.ndarray:
    try:
        return np.concatenate([pipe(torch.from_numpy(g), torch.from_numpy(c2w[i:i + chunk]),
                                    torch.from_numpy(fov[i:i + chunk])).float().clamp(0, 1).cpu().numpy()
                               for i in range(0, len(c2w), chunk)])
    except torch.OutOfMemoryError:  # windowed models on close views of large Gaussians: one view per call
        torch.cuda.empty_cache()
        return render_model(pipe, g, c2w, fov, 1) if chunk > 1 else None


def evaluate_objects(pipe, data: Path, scenes: list[int], full_dir: Path | None, device,
                     views: list[int] | None = None) -> list[dict]:
    """Per-view rows of the given views (default all 28) of every object."""
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    for n, scene in enumerate(scenes):
        name = f"scene_{scene:04d}"
        g, c2w, fov = load_gaussians(data / "h5s" / f"{name}.h5")
        ids = list(range(len(c2w))) if views is None else views
        c2w, fov = c2w[ids], fov[ids]
        refs = [read_png(data / "renders" / f"{name}_view_{v}.png") for v in ids]
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w))
        raster, _ = rasterize_alpha(torch.from_numpy(g).to(device), viewmats, Ks)
        own = np.round(raster * 255) / 255
        alpha = None
        if full_dir is not None:
            full = load_full(full_dir / f"{name}.h5", device)
            full_g = torch.cat([full[k].reshape(len(full["means"]), -1) for k in ("means", "scales", "rotations", "colors", "opacities")], 1)
            _, alpha = rasterize_alpha(full_g, viewmats, Ks)
        model = render_model(pipe, g, c2w, fov)
        for j, v in enumerate(ids):
            ref, mask = refs[j], None if alpha is None else alpha[j] > 0.5
            row = {"scene": scene, "view": v, "distance": DISTANCE[v]}
            for key, im in (("model", model[j]), ("raster", raster[j])):
                c_im, c_ref = crop([im, ref], ref)
                row[f"{key}_psnr"] = psnr(c_im, c_ref)
                row[f"{key}_masked_psnr"] = (psnr(im[mask], ref[mask]) if mask is not None and mask.any() else None)
                with torch.no_grad():
                    row[f"{key}_ssim"] = ssim(chw(c_im, device), chw(c_ref, device)).item()
                    row[f"{key}_lpips"] = lpips_fn(chw(c_im, device) * 2 - 1, chw(c_ref, device) * 2 - 1).item()
            row["model_vs_raster_psnr"] = psnr(*crop([model[j], own[j]], own[j]))
            rows.append(row)
        if (n + 1) % 50 == 0:
            print(n + 1, "objects", flush=True)
    return rows


def per_object(rows: list[dict], key: str, views=None) -> float:
    by = {}
    for r in rows:
        if r.get(key) is not None and (views is None or (r["view"] in views and r["distance"] == 1.7)):
            by.setdefault(r["scene"], []).append(r[key])
    return float(np.mean([np.mean(v) for v in by.values()])) if by else float("nan")


def summarize(rows: list[dict]) -> None:
    print(f"{len({r['scene'] for r in rows})} objects (means over objects)")
    for who in ("model", "raster"):
        print(f"  {who:7s} 4 views {per_object(rows, who + '_psnr', VIEWS):.2f}  28 views {per_object(rows, who + '_psnr'):.2f}"
              f"  masked {per_object(rows, who + '_masked_psnr'):.2f}  SSIM {per_object(rows, who + '_ssim'):.4f}"
              f"  LPIPS {per_object(rows, who + '_lpips'):.4f}")
        print("          by distance " + ", ".join(
            f"{d}: {per_object([r for r in rows if r['distance'] == d], who + '_psnr'):.2f}" for d, _ in DISTANCES))
    print(f"  model against gsplat on its own input, 4 views: {per_object(rows, 'model_vs_raster_psnr', VIEWS):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22", help="Hugging Face id, directory or .pt checkpoint")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and renders/")
    ap.add_argument("--objects", type=Path, default=Path("paper/splits/fresh300.json"))
    ap.add_argument("--full", type=Path, default=None, help="full splats (paper.data.full_splats) for masked PSNR")
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th object from the i-th, to split a run over GPUs")
    ap.add_argument("--out", type=Path, default=None, help="JSONL of per-view rows")
    a = ap.parse_args()
    device = torch.device("cuda")
    i, n = map(int, a.shard.split("/"))
    rows = evaluate_objects(load_model(a.model, device), a.data, objects(a.objects, a.limit)[i::n], a.full, device)
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summarize(rows)


if __name__ == "__main__":
    main()
