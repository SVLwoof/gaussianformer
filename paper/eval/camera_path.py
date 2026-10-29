"""Camera path table: the first 30 held-out objects along a smooth 96-frame orbit, one turn with the distance between
1.35 and 2.05 and the elevation rising and falling twice, offset so no frame repeats a training camera. Rendered by
the model, by gsplat on the 20k input and by gsplat on the full splat (the reference, quantized to 8 bits). Per frame:
PSNR on evaluate.py's crop. Temporal consistency: PSNR of the model's frame-to-frame change against the reference's,
over the whole frame, and the same for gsplat on the input. Writes camera_path.jsonl and reference-vs-model videos
of the first --videos objects to --out. Needs <data>/full_h5s (paper/data/full_splats.py).

  python -m paper.eval.camera_path --data data/val --out camera_path/
"""
import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from evaluate import crop, load_model, psnr
from gaussianformer.splat import to_tensor
from gaussianformer.utils.cameras import look_at, to_gsplat
from paper.eval.protocol import load_full, objects, rasterize
from training.dataset import load_gaussians

FRAMES = 96


def path_cameras() -> np.ndarray:
    """Camera-to-world matrices [96, 4, 4] of the path."""
    t = np.arange(FRAMES) / FRAMES
    radius = 1.7 + 0.35 * np.sin(2 * np.pi * t)                 # 1.35 .. 2.05
    elev = 0.25 + 0.15 * np.sin(4 * np.pi * t + 0.7)              # fraction of the radius
    theta = 2 * np.pi * t + 0.13                                  # offset so no frame repeats a training view
    return np.stack([look_at(np.array([r * np.cos(a), e * r, r * np.sin(a)], np.float32), np.zeros(3, np.float32),
                             np.array([0, 1, 0], np.float32)) for r, e, a in zip(radius, elev, theta, strict=True)])


def render_path(pipe, data: Path, scene: int, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference, gsplat on the input and the model along the path, each [96, 512, 512, 3]."""
    c2w = path_cameras()
    viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w))
    with torch.no_grad():
        raster = lambda g: np.concatenate([rasterize(g, viewmats[i:i + 16], Ks[i:i + 16]).cpu().numpy()
                                           for i in range(0, FRAMES, 16)])
        name = f"scene_{scene:04d}"
        gt = np.round(raster(to_tensor(load_full(data / "full_h5s" / f"{name}.h5", device)).to(device)) * 255) / 255
        g20 = torch.from_numpy(load_gaussians(data / "h5s" / f"{name}.h5")[0])
        inp = raster(g20.to(device))
    model = np.concatenate([pipe(g20, torch.from_numpy(c2w[i:i + 14]), 45.0).float().clamp(0, 1).cpu().numpy()
                            for i in range(0, FRAMES, 14)])
    return gt, inp, model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shahafvl/gaussianformer-v22")
    ap.add_argument("--data", type=Path, default=Path("data/val"), help="directory with h5s/ and full_h5s/")
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"))
    ap.add_argument("--limit", type=int, default=30, help="the first N objects")
    ap.add_argument("--videos", type=int, default=4, help="write videos of the first N objects")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    pipe = load_model(a.model, device)

    rows = []
    for k, scene in enumerate(objects(a.objects, a.limit)):
        gt, inp, model = render_path(pipe, a.data, scene, device)
        per_frame = [psnr(*crop([model[i], gt[i]], gt[i])[::-1]) for i in range(FRAMES)]
        per_frame_input = [psnr(*crop([inp[i], gt[i]], gt[i])[::-1]) for i in range(FRAMES)]
        dm, dg, di = np.diff(model, axis=0), np.diff(gt, axis=0), np.diff(inp, axis=0)
        temporal = lambda d: 10 * np.log10(1 / (np.mean((d - dg) ** 2) + 1e-12))
        rows.append({"scene": scene, "psnr_mean": float(np.mean(per_frame)), "psnr_min": float(np.min(per_frame)),
                     "psnr_std": float(np.std(per_frame)), "input_psnr_mean": float(np.mean(per_frame_input)),
                     "temporal_psnr": float(temporal(dm)), "input_temporal_psnr": float(temporal(di))})
        if k < a.videos:
            video = np.concatenate([gt, model], axis=2)
            iio.imwrite(a.out / f"scene_{scene:04d}_reference_vs_model.mp4", (video * 255).round().astype(np.uint8),
                        fps=24)
        print(f"scene_{scene:04d}", {k2: round(v, 2) for k2, v in rows[-1].items() if k2 != "scene"}, flush=True)
    (a.out / "camera_path.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for key in ("psnr_mean", "psnr_min", "psnr_std", "input_psnr_mean", "temporal_psnr", "input_temporal_psnr"):
        print(f"{key:20s} {np.mean([r[key] for r in rows]):.2f}")


if __name__ == "__main__":
    main()
