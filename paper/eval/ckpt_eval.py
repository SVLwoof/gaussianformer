"""Evaluate a checkpoint of training/train.py (harness arms, N-sweep) with the main table's protocol
(paper/eval/metrics.py): on the 300 held-out objects, and on up to 300 of the run's own training objects at their
training views, the first 300 in file-name order.

  python -m paper.eval.ckpt_eval --checkpoint checkpoints/paper/full/main/step_33000.pt \\
      --train_objects paper/splits/n1000.json --out full.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_model
from paper.eval.metrics import PAIRINGS, evaluate_objects
from paper.eval.protocol import objects


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help=".pt checkpoint (or a Hugging Face id)")
    ap.add_argument("--heldout_data", type=Path, default=Path("data/val"))
    ap.add_argument("--heldout_objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--train_data", type=Path, default=Path("data/train"))
    ap.add_argument("--train_objects", type=Path, default=None,
                    help="the run's training objects (paper/splits/n*.json); default: every object in --train_data")
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects of each set")
    ap.add_argument("--out", type=Path, default=None, help="JSONL of per-view rows")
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
        rows += [dict(split=split, **r) for r in evaluate_objects(pipe, data, scenes, device)]
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(a.checkpoint)
    for split in sets:
        sel = [r for r in rows if r["split"] == split]
        print(f"{split} ({len(sel) // 4} objects):")
        for key in PAIRINGS:
            print(f"  {key:16s} PSNR {np.mean([r[key + '_psnr'] for r in sel]):.2f}  "
                  f"SSIM {np.mean([r[key + '_ssim'] for r in sel]):.4f}  "
                  f"LPIPS {np.mean([r[key + '_lpips'] for r in sel]):.4f}")


if __name__ == "__main__":
    main()
