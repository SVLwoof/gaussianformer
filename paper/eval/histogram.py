"""Histogram figure data: per-object PSNR (mean over its views) of the model and of gsplat on the same input, in 2 dB
bins from 22 to 54 dB, from the rows of paper/eval/metrics.py. Writes the pgfplots table (ybar interval, so the last
row only closes the axis).

  python -m paper.eval.histogram --rows fresh300.jsonl --out figures/data/heldout_hist.dat
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    by_scene = defaultdict(list)
    for line in a.rows.read_text().splitlines():
        r = json.loads(line)
        by_scene[r["scene"]].append(r)
    model = [np.mean([r["model_psnr"] for r in rs]) for rs in by_scene.values()]
    raster = [np.mean([r["raster_psnr"] for r in rs]) for rs in by_scene.values()]
    edges = np.arange(22, 56, 2)
    hm, hr = np.histogram(model, edges)[0], np.histogram(raster, edges)[0]
    rows = [f"{lo} {m} {r}" for lo, m, r in zip(edges[:-1], hm, hr, strict=True)]
    lines = ["lo model gsplat", *rows, f"{edges[-1]} 0 0"]
    a.out.write_text("\n".join(lines) + "\n")
    print(f"{len(model)} objects: model {min(model):.1f} to {max(model):.1f} dB, median {np.median(model):.1f}; "
          f"gsplat {min(raster):.1f} to {max(raster):.1f} dB")


if __name__ == "__main__":
    main()
