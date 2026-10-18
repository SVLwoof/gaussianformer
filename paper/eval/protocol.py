"""The paper's evaluation protocol, shared by the scripts in paper/eval: the four evaluation views, the object lists,
gsplat with the ground truth's settings and the full (unpruned) splats. The crop and PSNR are evaluate.py's.

Data layout (data/prepare.py, paper/data/full_splats.py):
  <data>/h5s/scene_NNNN.h5           20k-Gaussian input and cameras
  <data>/renders/scene_NNNN_view_V.png  ground truth, gsplat of the full splat
  <data>/full_h5s/scene_NNNN.h5      the full splat (only needed by the scripts that render new cameras)
"""
import json
from pathlib import Path

import gsplat
import h5py
import imageio.v3 as iio
import numpy as np
import torch

from gaussianformer.splat import FIELDS

VIEWS = [0, 4, 7, 11]  # distance 1.7, every other angle of the 14


def objects(path: Path, limit: int | None = None) -> list[int]:
    """Object indices from a split file (a list of indices, or data/splits/{train,val}.json entries)."""
    items = [o["scene"] if isinstance(o, dict) else o for o in json.loads(path.read_text())]
    return items[:limit]


def read_png(path: Path) -> np.ndarray:
    return iio.imread(path)[..., :3].astype(np.float32) / 255.0


def rasterize(g: torch.Tensor, viewmats: torch.Tensor, Ks: torch.Tensor, resolution: int = 512,
              clamp: bool = True) -> torch.Tensor:
    """gsplat render of Gaussians [N, 14] with the settings of the ground truth -> [V, H, W, 3], clamped to [0, 1]
    unless `clamp` is off (the timing and memory measurements leave it out)."""
    image = gsplat.rasterization(
        means=g[:, :3], quats=g[:, 6:10], scales=g[:, 3:6], opacities=g[:, 13], colors=g[:, 10:13],
        viewmats=viewmats, Ks=Ks, width=resolution, height=resolution, sh_degree=None, eps2d=0.3,
        render_mode="RGB", near_plane=0.01, packed=True)[0]
    return image.clamp(0, 1) if clamp else image


def load_full(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """Full splat as a dict of activated values (opacities [N]), the format of gaussianformer.splat.prune."""
    with h5py.File(path) as f:
        full = {k: torch.from_numpy(np.asarray(f[k], dtype=np.float32)).to(device) for k in FIELDS}
    full["opacities"] = full["opacities"].reshape(-1)
    return full


def chw(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """[H, W, 3] image -> [1, 3, H, W] tensor, the layout of gaussianformer.splat.ssim and LPIPS."""
    return torch.from_numpy(x).permute(2, 0, 1)[None].to(device)
