"""Tile-shift test and coherence per frequency band, on the native-resolution crops saved by
paper/eval/gap_frequency.py (CPU only). Each crop is split into 16 x 16 tiles that contain the object; every tile of
the model (and of gsplat on the input) may shift by up to 2 px to best match the reference, and we report how much of
the error the shifts remove. Coherence per band (the bands of gap_frequency.py) is
Re(sum F_x conj F_ref) / sqrt(sum |F_x|^2 sum |F_ref|^2): 1 when the detail is in the right place, lower when it is
displaced or unrelated.

  python -m paper.eval.gap_shift --crops gap_crops/ --out gap_shift.jsonl
"""
import argparse
import itertools
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from paper.eval.gap_frequency import EDGES

T, R = 16, 2
SHIFTS = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]


def tile_shift_mse(x: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """MSE without and with the best per-tile shift (tiles with object content only)."""
    H, W = ref.shape[:2]
    pad = np.pad(x, ((R, R), (R, R), (0, 0)), mode="edge")
    base = best = 0.0
    n = 0
    for y in range(0, H - T + 1, T):
        for xx in range(0, W - T + 1, T):
            r = ref[y:y + T, xx:xx + T]
            if r.max() < 0.02:
                continue
            errs = [((pad[y + R + dy:y + R + dy + T, xx + R + dx:xx + R + dx + T] - r) ** 2).mean() for dy, dx in SHIFTS]
            base += errs[SHIFTS.index((0, 0))]
            best += min(errs)
            n += 1
    return base / max(n, 1), best / max(n, 1)


def band_coherence(x: np.ndarray, ref: np.ndarray) -> list[float]:
    H, W = ref.shape[:2]
    win = np.outer(np.hanning(H), np.hanning(W))[..., None]
    fx, fr = np.fft.fft2(x * win, axes=(0, 1)), np.fft.fft2(ref * win, axes=(0, 1))
    fy, fxx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    rad = np.sqrt(fy ** 2 + fxx ** 2)[..., None].repeat(3, -1)
    out = []
    for lo, hi in itertools.pairwise(EDGES):
        m = (rad >= lo) & (rad < hi)
        num = np.real((fx[m] * np.conj(fr[m])).sum())
        out.append(float(num / np.sqrt((np.abs(fx[m]) ** 2).sum() * (np.abs(fr[m]) ** 2).sum() + 1e-12)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for refp in sorted(a.crops.glob("*_reference.png")):
        stem = refp.name[: -len("_reference.png")]
        ref = iio.imread(refp)[..., :3] / 255.0
        row = {"view": stem}
        for k in ("model", "raster"):
            x = iio.imread(a.crops / f"{stem}_{k}.png")[..., :3] / 255.0
            row[f"{k}_mse"], row[f"{k}_mse_shift"] = tile_shift_mse(x, ref)
            row[f"{k}_coh"] = band_coherence(x, ref)
        rows.append(row)
        if len(rows) % 200 == 0:
            print(len(rows), flush=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    ps = lambda m: 10 * np.log10(1 / np.mean(m))
    for k in ("model", "raster"):
        b, s = np.array([r[f"{k}_mse"] for r in rows]), np.array([r[f"{k}_mse_shift"] for r in rows])
        print(f"{k}: tile PSNR {ps(b):.2f} -> {ps(s):.2f} with +-{R} px shifts per {T} px tile "
              f"(error removed: pooled {1 - s.sum() / b.sum():.3f}, mean per view {np.mean(1 - s / b):.3f})")
    for k in ("model", "raster"):
        c = np.array([r[f"{k}_coh"] for r in rows])
        print(f"{k} coherence per band:", " ".join(f"{v:.3f}" for v in c.mean(0)))


if __name__ == "__main__":
    main()
