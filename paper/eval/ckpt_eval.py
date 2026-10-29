"""Evaluate a harness or N-sweep checkpoint of training/train.py: PSNR, SSIM and LPIPS of the model and of gsplat on
the input against the unpruned render, on the 4 evaluation views (distance 1.7) of the 300 development held-out
objects and of up to 300 of the run's own training objects, the first 300 in file-name order. With --control (the
rows of another arm), also the paired difference in held-out PSNR with a 95% bootstrap interval over objects
(10,000 resamples of the same objects for both arms), as in the ablation table.

  python -m paper.eval.ckpt_eval --checkpoint checkpoints/paper/full/main/step_33000.pt \\
      --train_objects paper/splits/n1000.json --out full.jsonl
  python -m paper.eval.ckpt_eval --checkpoint checkpoints/paper/no_footprint/main/step_33000.pt \\
      --train_objects paper/splits/n1000.json --out no_footprint.jsonl --control full.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluate import load_model
from paper.eval.metrics import evaluate_objects
from paper.eval.protocol import VIEWS, objects


def per_object(rows: list[dict], split: str, key: str = "model_psnr") -> dict[int, float]:
    by = defaultdict(list)
    for r in rows:
        if r["split"] == split:
            by[r["scene"]].append(r[key])
    return {s: float(np.mean(v)) for s, v in by.items()}


def paired_difference(arm: dict[int, float], control: dict[int, float], n: int = 10_000) -> tuple[float, float, float]:
    """Mean of arm - control over the common objects and its 95% bootstrap interval (the same objects resampled)."""
    d = np.array([arm[s] - control[s] for s in sorted(set(arm) & set(control))])
    means = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), *np.percentile(means, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help=".pt checkpoint (or a Hugging Face id or directory)")
    ap.add_argument("--heldout_data", type=Path, default=Path("data/val"))
    ap.add_argument("--heldout_objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--train_data", type=Path, default=Path("data/train"))
    ap.add_argument("--train_objects", type=Path, default=None,
                    help="the run's training objects (paper/splits/n*.json); default: every object in --train_data")
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects of each set")
    ap.add_argument("--out", type=Path, default=None, help="JSONL of per-view rows")
    ap.add_argument("--control", type=Path, default=None, help="rows of the control arm, for the paired difference")
    a = ap.parse_args()
    device = torch.device("cuda")
    pipe = load_model(a.checkpoint, device)
    if a.train_objects:
        train = objects(a.train_objects)
    else:
        train = [int(p.stem.split("_")[1]) for p in (a.train_data / "h5s").glob("scene_*.h5")]
    train = sorted(set(train), key=lambda s: f"scene_{s:04d}")[:a.n_train][:a.limit]
    sets = {"heldout": (a.heldout_data, objects(a.heldout_objects, a.limit)), "train": (a.train_data, train)}
    rows = []
    for split, (data, scenes) in sets.items():
        rows += [dict(split=split, **r) for r in evaluate_objects(pipe, data, scenes, None, device, VIEWS)]
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(a.checkpoint)
    for split in sets:
        print(f"{split} ({len(per_object(rows, split))} objects):")
        for who in ("model", "raster"):
            print(f"  {who:7s} PSNR {np.mean(list(per_object(rows, split, who + '_psnr').values())):.2f}  "
                  f"SSIM {np.mean(list(per_object(rows, split, who + '_ssim').values())):.4f}  "
                  f"LPIPS {np.mean(list(per_object(rows, split, who + '_lpips').values())):.4f}")
        print(f"  model against gsplat on its own input: "
              f"{np.mean(list(per_object(rows, split, 'model_vs_raster_psnr').values())):.2f}")
    if a.control:
        control = [json.loads(line) for line in a.control.read_text().splitlines()]
        mean, lo, hi = paired_difference(per_object(rows, "heldout"), per_object(control, "heldout"))
        print(f"held-out PSNR minus the control's: {mean:+.2f} dB, 95% interval {lo:+.2f} to {hi:+.2f}")


if __name__ == "__main__":
    main()
