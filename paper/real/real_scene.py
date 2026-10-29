"""Real captures table: a region of a captured 3DGS scene, rendered by the model at several input sizes.

The region is the cube of half-size --half (world units) around --center, without Gaussians larger than a quarter of
it, normalized into [-0.45, 0.45]^3 like the training objects (color is the degree-0 term). The reference is gsplat
of every Gaussian in the region. For each --keeps size the region is pruned with the released tooling
(`gaussianformer.splat.prune`, recovery on) and rendered by the model and by gsplat from the orbit cameras at
--radius; --upper keeps the 7 cameras above the horizon. PSNR, SSIM and LPIPS on the whole frame, mean over the views.
Writes the renders, a comparison sheet per view and scores.json to --out, and with --figure_views the cropped tiles
of the real-scene figure.

  python -m paper.real.real_scene --ply data/mipnerf360/bonsai_splat/splat.ply --out real/bonsai_h2.0 \\
      --half 2.0 --keeps 20000,80000,160000 --upper --figure_views 1,4
"""
import argparse
import json
import time
from pathlib import Path

import lpips
import numpy as np
import roma
import torch
from PIL import Image, ImageDraw

from evaluate import load_model
from gaussianformer.splat import TO_Y_UP, prune, read_ply, ssim, to_tensor
from gaussianformer.utils.cameras import orbit, to_gsplat
from paper.eval.protocol import chw, rasterize


def cut_region(g: dict[str, np.ndarray], center: np.ndarray, half: float, up: str) -> dict[str, np.ndarray]:
    """Gaussians inside the cube, without those larger than a quarter of it, turned Y-up and scaled into
    [-0.45, 0.45]^3."""
    rel = g["means"] - center
    inside = (np.abs(rel) < half).all(1) & (g["scales"].max(1) < 0.25 * half)
    R, s = TO_Y_UP[up], 0.45 / half
    rot = roma.unitquat_to_rotmat(torch.from_numpy(g["rotations"][inside])[:, [1, 2, 3, 0]])
    return {"means": (rel[inside] @ R.T * s).astype(np.float32), "scales": g["scales"][inside] * s,
            "rotations": roma.rotmat_to_unitquat(torch.from_numpy(R) @ rot)[:, [3, 0, 1, 2]].numpy(),
            "colors": g["colors"][inside], "opacities": g["opacities"][inside]}


def figure_box(ref: np.ndarray, pad: int = 10) -> tuple[int, int, int, int]:
    """Square box around the reference's content (mean over channels above 0.03), as cut for the paper figure."""
    ys, xs = np.where(ref.mean(-1) > 0.03)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + pad
    return cx - half, cy - half, cx + half, cy + half


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", type=Path, required=True, help="3DGS PLY of the scene (paper/real/train_3dgs.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--center", default="0,0,0", help="cube center in the PLY's frame")
    ap.add_argument("--half", type=float, required=True, help="cube half-size in world units")
    ap.add_argument("--up", default="y", choices=TO_Y_UP)
    ap.add_argument("--keeps", default="20000,80000,160000", help="input sizes")
    ap.add_argument("--radius", type=float, default=1.7)
    ap.add_argument("--upper", action="store_true", help="only the orbit cameras above the horizon")
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--figure_views", default=None, help="views to crop for the figure, e.g. 1,4")
    ap.add_argument("--figure_keep", type=int, default=80000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    g = read_ply(a.ply)
    print(f"{a.ply.name}: {len(g['means'])} Gaussians", flush=True)
    full = cut_region(g, np.array([float(x) for x in a.center.split(",")], np.float32), a.half, a.up)
    full = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in full.items()}
    print(f"region: {len(full['means'])} Gaussians", flush=True)

    c2w = orbit(14, a.radius)[::2 if a.upper else 1]
    viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w))

    @torch.no_grad()
    def raster(t: torch.Tensor) -> np.ndarray:
        return np.concatenate([rasterize(t, viewmats[v:v + 1], Ks[v:v + 1]).cpu().numpy() for v in range(len(c2w))])

    pipe = load_model(a.model, device)
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    psnr = lambda x, y: 10 * np.log10(1 / (float(((x - y) ** 2).mean()) + 1e-12))  # whole frame, no crop
    gt = raster(to_tensor(full).to(device))
    save = lambda im, name: Image.fromarray((im * 255).round().astype(np.uint8)).save(a.out / name)
    for v in range(len(c2w)):
        save(gt[v], f"gt_v{v:02d}.png")

    scores, columns = {}, {}
    for keep in [int(k) for k in a.keeps.split(",")]:
        inputs = to_tensor(prune(full, keep)).to(device)
        from_input = raster(inputs)
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        try:
            model = np.concatenate([pipe(inputs, torch.from_numpy(c2w[v:v + 1]), 45.0).float().clamp(0, 1).cpu().numpy()
                                    for v in range(len(c2w))])
        except (torch.OutOfMemoryError, RuntimeError) as e:
            print(f"keep {keep}: failed: {str(e)[:160]}", flush=True)
            torch.cuda.empty_cache()
            continue
        seconds, peak = (time.time() - t) / len(c2w), torch.cuda.max_memory_allocated() / 2**30
        row = {"seconds_per_view": seconds, "peak_gb": peak, "n": len(inputs)}
        with torch.no_grad():
            for key, ims in (("model", model), ("raster", from_input)):
                row[f"{key}_psnr"] = float(np.mean([psnr(ims[v], gt[v]) for v in range(len(c2w))]))
                row[f"{key}_ssim"] = float(np.mean([ssim(chw(ims[v], device), chw(gt[v], device)).item()
                                                    for v in range(len(c2w))]))
                row[f"{key}_lpips"] = float(np.mean([
                    lpips_fn(chw(ims[v], device) * 2 - 1, chw(gt[v], device) * 2 - 1).item() for v in range(len(c2w))]))
        scores[keep] = row
        columns[keep] = (from_input, model)
        for v in range(len(c2w)):
            save(model[v], f"model_n{keep}_v{v:02d}.png")
            save(from_input[v], f"raster_n{keep}_v{v:02d}.png")
        print(f"keep {keep}: model {row['model_psnr']:.2f} dB / SSIM {row['model_ssim']:.4f} / "
              f"LPIPS {row['model_lpips']:.4f} | rasterized input {row['raster_psnr']:.2f} / {row['raster_ssim']:.4f} / "
              f"{row['raster_lpips']:.4f} | {seconds:.1f} s/view, {peak:.1f} GB", flush=True)
        (a.out / "scores.json").write_text(json.dumps(scores))

    # Sheets: ground truth, then the rasterized input and the model for every input size.
    for v in sorted({0, len(c2w) // 4, len(c2w) // 2, 3 * len(c2w) // 4}):
        tiles = [("full region", gt[v])] + [x for k, (r, m) in columns.items()
                                            for x in ((f"rasterized {k // 1000}k", r[v]), (f"model {k // 1000}k", m[v]))]
        sheet = Image.new("RGB", (512 * len(tiles), 512))
        d = ImageDraw.Draw(sheet)
        for i, (label, im) in enumerate(tiles):
            sheet.paste(Image.fromarray((im * 255).round().astype(np.uint8)), (512 * i, 0))
            d.text((512 * i + 6, 6), label, fill=(255, 255, 0))
        sheet.save(a.out / f"sheet_v{v:02d}.png")

    if a.figure_views and a.figure_keep in columns:
        r, m = columns[a.figure_keep]
        k = f"{a.figure_keep // 1000}k"
        for v in [int(x) for x in a.figure_views.split(",")]:
            box = figure_box(np.round(gt[v] * 255) / 255)  # box of the saved 8-bit reference
            for name, im in (("reference", gt[v]), (f"raster{k}", r[v]), (f"model{k}", m[v])):
                Image.fromarray((im * 255).round().astype(np.uint8)).crop(box).save(a.out / f"v{v:02d}_{name}.png")


if __name__ == "__main__":
    main()
