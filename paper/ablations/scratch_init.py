"""The random initialization of the stage ablation's from-scratch arms: GaussianFormer with the default config (the
architecture of RenderFormer's weights, 8 px patches), PyTorch's default initialization under torch.manual_seed(0) on
the CPU, saved as a training/train.py checkpoint for --init.

  python -m paper.ablations.scratch_init --out checkpoints/paper/stages/scratch_init.pt
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from gaussianformer.models.config import GaussianFormerConfig
from gaussianformer.models.gaussianformer import GaussianFormer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    model = GaussianFormer(GaussianFormerConfig())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 0, "epoch": 0, "config": asdict(model.config), "trainable": None,
                "model_state_dict": model.state_dict()}, a.out)
    print(f"wrote {a.out}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")


if __name__ == "__main__":
    main()
