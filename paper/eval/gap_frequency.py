"""Gap analysis: where the model's error sits, by frequency band and on edges, on the held-out objects (views 0, 4,
7, 11; same model and rasterization as paper/eval/metrics.py).

The analysis runs on the native-resolution crop: the square box of evaluate.crop (12 px margin), not resized to
512 px, so frequencies are in cycles per rendered pixel (evaluate.crop upsamples with nearest neighbor, which adds
spectral replicas). The 8-bit crops (reference, model, raster) are saved to --crops for paper/eval/gap_shift.py and
paper/eval/gap_overlap.py; each row has the box (y0, y1, x0, x1 in the 512 px frame).

(a) Frequency bands. Per crop and channel: a separable Hann window, the 2-D FFT, radial frequency
r = sqrt(fx^2 + fy^2) in cycles per pixel. Octave bands with edges 0, 1/64, 1/32, 1/16, 1/8, 1/4, and the top band
holds everything above 1/4 up to the corner (0.71). Per band: err_share = the band's share of the error energy
|F(x - ref)|^2, power ratio = band power of x over band power of ref. A Tukey window (alpha 0.25) checks the choice.

(b) Edges. Sobel gradient magnitude of the gray reference (mean of RGB) on the native crop; edge pixels are the top
10% of the crop's pixels by gradient rank. Per view: MSE of model and raster on edge pixels, on the rest, and on
"flat object" pixels (not edge, reference above 0.02), and the share of the squared error on edge pixels.

  python -m paper.eval.gap_frequency --data data/val --out gap_frequency.jsonl --crops gap_crops/
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from evaluate import crop, load_model, psnr
from gaussianformer.utils.cameras import to_gsplat
from paper.eval.protocol import VIEWS, objects, rasterize, read_png
from training.dataset import load_gaussians

EDGES = [0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1.0]
BANDS = [f"{a:.4f}-{b:.4f}" if b < 1 else f"{a:.4f}-0.7071" for a, b in itertools.pairwise(EDGES)]


def box(ref: np.ndarray, pad: int = 12) -> tuple[int, int, int, int]:
    """The window evaluate.crop cuts before resizing (same arithmetic)."""
    ys, xs = np.where(ref.mean(-1) > 0.02)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + pad
    size = ref.shape[0]
    return max(0, cy - half), min(size, cy + half), max(0, cx - half), min(size, cx + half)


def tukey(n: int, alpha: float = 0.25) -> np.ndarray:
    t = np.arange(n) / (n - 1)
    w = np.ones(n)
    lo, hi = t < alpha / 2, t > 1 - alpha / 2
    w[lo] = 0.5 * (1 + np.cos(np.pi * (2 * t[lo] / alpha - 1)))
    w[hi] = 0.5 * (1 + np.cos(np.pi * (2 * t[hi] / alpha - 2 / alpha + 1)))
    return w


def band_index(h: int, w: int) -> np.ndarray:
    r = np.hypot(*np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij"))
    return np.digitize(r, EDGES[1:-1])  # 0..5


def band_power(x: np.ndarray, window: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sum of |FFT|^2 over channels, per band, normalized by the window energy (per-pixel power)."""
    p = (np.abs(np.fft.fft2(x * window[..., None], axes=(0, 1))) ** 2).sum(-1)
    return np.bincount(idx.ravel(), p.ravel(), minlength=len(BANDS)) / (window ** 2).sum()


def spectral(ref, model, raster, window, idx) -> dict:
    out = {}
    for key, x in (("model", model), ("raster", raster)):
        pe = band_power(x - ref, window, idx)
        out[f"{key}_err_power"] = pe.tolist()
        out[f"{key}_err_share"] = (pe / pe.sum()).tolist()
        out[f"{key}_power"] = band_power(x, window, idx).tolist()
    out["ref_power"] = band_power(ref, window, idx).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--data", type=Path, default=Path("data/val"))
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects")
    ap.add_argument("--out", type=Path, required=True, help="JSONL of per-view rows")
    ap.add_argument("--crops", type=Path, required=True, help="directory for the native-resolution 8-bit crops")
    a = ap.parse_args()
    a.crops.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    pipe = load_model(a.model, device)
    scenes = objects(a.objects, a.limit)

    rows = []
    for scene in scenes:
        name = f"scene_{scene:04d}"
        g, c2w, fov = load_gaussians(a.data / "h5s" / f"{name}.h5")
        gt_all = [read_png(a.data / "renders" / f"{name}_view_{v}.png") for v in VIEWS]
        viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w[VIEWS]))
        with torch.no_grad():
            raster = rasterize(torch.from_numpy(g).to(device), viewmats, Ks).cpu().numpy()
        model = pipe(torch.from_numpy(g), torch.from_numpy(c2w[VIEWS]),
                     torch.from_numpy(fov[VIEWS])).float().clamp(0, 1).cpu().numpy()
        for j, v in enumerate(VIEWS):
            gt = gt_all[j]
            e_gt, e_raster, e_model = crop([gt, raster[j], model[j]], gt)  # evaluation crop, for the PSNR check
            y0, y1, x0, x1 = box(gt)
            # the 8-bit quantization of evaluate.crop (truncation)
            u8 = {k: (np.clip(im[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
                  for k, im in (("reference", gt), ("model", model[j]), ("raster", raster[j]))}
            for k, im in u8.items():
                Image.fromarray(im).save(a.crops / f"{name}_view_{v}_{k}.png")
            ref, mo, ra = (u8[k].astype(np.float64) / 255.0 for k in ("reference", "model", "raster"))
            h, w = ref.shape[:2]
            idx = band_index(h, w)
            row = {"scene": scene, "view": v, "box": [int(y0), int(y1), int(x0), int(x1)],
                   "eval_model_psnr": psnr(e_model, e_gt), "eval_raster_psnr": psnr(e_raster, e_gt),
                   "native_model_psnr": psnr(mo, ref), "native_raster_psnr": psnr(ra, ref)}
            row["hann"] = spectral(ref, mo, ra, np.outer(np.hanning(h), np.hanning(w)), idx)
            row["tukey"] = spectral(ref, mo, ra, np.outer(tukey(h), tukey(w)), idx)
            gray = ref.mean(-1)
            grad = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1))
            # exactly the top 10% by rank (a quantile threshold breaks on views where > 90% of the crop has no gradient)
            edge = np.zeros(grad.size, bool)
            edge[np.argsort(grad, axis=None, kind="stable")[-round(0.1 * grad.size):]] = True
            edge = edge.reshape(grad.shape)
            flat_obj = ~edge & (gray > 0.02)
            row["edge_frac"] = float(edge.mean())
            row["flat_object_frac"] = float(flat_obj.mean())
            for key, x in (("model", mo), ("raster", ra)):
                se = ((x - ref) ** 2).sum(-1)
                row[f"{key}_edge_err_share"] = float(se[edge].sum() / se.sum())
                for mk, m in (("edge", edge), ("rest", ~edge), ("flat_object", flat_obj)):
                    row[f"{key}_{mk}_mse"] = float(((x - ref) ** 2)[m].mean())
            rows.append(row)
        if len(rows) % 200 == 0:
            print(len(rows) // len(VIEWS), "objects", flush=True)

    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    db = lambda m: 10 * np.log10(1 / m)
    sides = [r["box"][1] - r["box"][0] for r in rows]
    print(f"\n{len(rows)} views of {len(scenes)} objects; native crop side: median {np.median(sides):.0f} px, "
          f"min {min(sides)}, max {max(sides)}")
    print(f"PSNR check, evaluation crop (512 px): model {np.mean([r['eval_model_psnr'] for r in rows]):.2f}, "
          f"raster {np.mean([r['eval_raster_psnr'] for r in rows]):.2f}")
    print(f"PSNR, native crop: model {np.mean([r['native_model_psnr'] for r in rows]):.2f}, "
          f"raster {np.mean([r['native_raster_psnr'] for r in rows]):.2f}")

    for win in ("hann", "tukey"):
        print(f"\n== frequency bands, {win} window (cycles/pixel); means over views; pooled = ratio of summed power ==")
        print("err share = fraction of the error energy in the band; pow ratio = band power of x / band power of ref;")
        print("err M/R = model error energy / raster error energy in the band (pooled, and median over views)")
        print(f"{'band':>15} {'err share M':>11} {'err share R':>11} {'(median M)':>10} {'(median R)':>10} "
              f"{'pow ratio M':>11} {'pow ratio R':>11} {'pooled M':>9} {'pooled R':>9} {'err M/R':>8} {'(median)':>8}")
        for b, band in enumerate(BANDS):
            S = lambda k: np.array([r[win][k][b] for r in rows])
            es_m, es_r = S("model_err_share").mean(), S("raster_err_share").mean()
            md_m, md_r = np.median(S("model_err_share")), np.median(S("raster_err_share"))
            pr_m, pr_r = (S("model_power") / S("ref_power")).mean(), (S("raster_power") / S("ref_power")).mean()
            pool_m, pool_r = S("model_power").sum() / S("ref_power").sum(), S("raster_power").sum() / S("ref_power").sum()
            ratio = S("model_err_power").sum() / S("raster_err_power").sum()
            ratio_md = np.median(S("model_err_power") / S("raster_err_power"))
            print(f"{band:>15} {es_m:11.3f} {es_r:11.3f} {md_m:10.3f} {md_r:10.3f} {pr_m:11.3f} {pr_r:11.3f} "
                  f"{pool_m:9.3f} {pool_r:9.3f} {ratio:8.1f} {ratio_md:8.1f}")

    print("\n== edges (top 10% Sobel of gray reference) vs rest; PSNR = mean over views of per-view PSNR ==")
    for key in ("model", "raster"):
        parts = []
        for mk in ("edge", "rest", "flat_object"):
            ms = np.array([r[f"{key}_{mk}_mse"] for r in rows])
            ms = ms[np.isfinite(ms)]  # flat_object is empty on views where the object is all edge
            parts.append(f"{mk} PSNR {np.mean(db(ms + 1e-12)):.2f} (pooled {db(ms.mean()):.2f}, n={len(ms)})")
        share = np.array([r[f"{key}_edge_err_share"] for r in rows])
        print(f"{key:6s}: " + ", ".join(parts) + "; share of squared error on edge pixels: "
              f"mean {share.mean():.3f}, median {np.median(share):.3f}")
    print(f"flat-object pixels: {np.mean([r['flat_object_frac'] for r in rows]):.3f} of the crop on average")


if __name__ == "__main__":
    main()
