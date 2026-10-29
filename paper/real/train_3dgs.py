"""Train a 3D Gaussian splat of one COLMAP scene (Mip-NeRF 360 layout, paper/real/fetch_mipnerf360.py) with gsplat,
with view-independent color (the degree-0 term only, which is what the model takes), and export it in a frame
aligned for the model: the origin at the point the cameras look at, +Y up.

Standard 3DGS recipe: initialization from the COLMAP points, L1 + 0.2 D-SSIM, gsplat's default densification, one
image per step; every 8th image is held out and its PSNR is reported. Writes <out>/splat.ply (3DGS format),
<out>/cameras.npz (camera-to-world in the aligned frame, OpenCV convention, and intrinsics) and <out>/train.json.

  python -m paper.real.train_3dgs --scene data/mipnerf360/bonsai --out data/mipnerf360/bonsai_splat
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import roma
import torch
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from PIL import Image
from plyfile import PlyData, PlyElement

from gaussianformer.splat import SH_C0, ssim


def read_colmap(d: Path):
    """cameras {id: (w, h, fx, fy, cx, cy)}, images [(name, qvec wxyz, tvec, camera id)] sorted by name, points."""
    cams, images = {}, []
    with open(d / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            n = {0: 3, 1: 4}[model]  # SIMPLE_PINHOLE, PINHOLE
            p = struct.unpack(f"<{n}d", f.read(8 * n))
            cams[cid] = (w, h, *((p[0], p[0], p[1], p[2]) if model == 0 else p))
    with open(d / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<i7di", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)
            images.append((name.decode(), (qw, qx, qy, qz), (tx, ty, tz), cid))
    xyz, rgb = [], []
    with open(d / "points3D.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, x, y, z, r, g, b, _ = struct.unpack("<Q3d3Bd", f.read(43))
            f.seek(8 * struct.unpack("<Q", f.read(8))[0], 1)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return cams, sorted(images), np.array(xyz, np.float32), np.array(rgb, np.float32) / 255


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True, help="directory with sparse/0 and images_4")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)

    cams, images, xyz, rgb = read_colmap(a.scene / "sparse" / "0")
    targets, viewmats, Ks = [], [], []
    for name, q, t, cid in images:
        im = Image.open(a.scene / "images_4" / name).convert("RGB")
        w, h, fx, fy, cx, cy = cams[cid]
        sx, sy = im.width / w, im.height / h
        Ks.append([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = roma.unitquat_to_rotmat(torch.tensor([q[1], q[2], q[3], q[0]])).numpy()
        w2c[:3, 3] = t
        viewmats.append(w2c)
        targets.append(torch.from_numpy(np.asarray(im)))
    W, H = im.width, im.height
    targets = torch.stack(targets).to(device)                     # [V, H, W, 3] uint8
    viewmats = torch.tensor(np.stack(viewmats), device=device)
    Ks = torch.tensor(Ks, dtype=torch.float32, device=device)
    test = torch.arange(len(images)) % 8 == 0
    train_ids = torch.nonzero(~test).flatten().tolist()
    centers = torch.linalg.inv(viewmats)[:, :3, 3]
    scene_scale = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
    print(f"{len(images)} images {W}x{H}, {len(xyz)} points, scene scale {scene_scale:.2f}", flush=True)

    pts = torch.from_numpy(xyz).to(device)
    dist = torch.cat([torch.cdist(pts[i:i + 2048], pts).topk(4, largest=False).values[:, 1:].mean(1)
                      for i in range(0, len(pts), 2048)])
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts.clone()),
        "scales": torch.nn.Parameter(dist.clamp_min(1e-7).log()[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=device).repeat(len(pts), 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((len(pts),), 0.1, device=device))),
        "colors": torch.nn.Parameter(torch.logit(torch.from_numpy(rgb).to(device).clamp(0.01, 0.99))),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
    optimizers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    means_decay = 0.01 ** (1 / a.steps)
    strategy = DefaultStrategy(verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    def render(ids):
        return rasterization(means=params["means"], quats=params["quats"], scales=params["scales"].exp(),
                             opacities=params["opacities"].sigmoid(), colors=params["colors"].sigmoid(),
                             viewmats=viewmats[ids], Ks=Ks[ids], width=W, height=H, sh_degree=None, eps2d=0.3,
                             render_mode="RGB", near_plane=0.01, packed=False)

    t0 = time.time()
    for step in range(a.steps):
        i = train_ids[torch.randint(len(train_ids), (1,)).item()]
        image, _, info = render([i])
        gt = targets[i][None].float() / 255
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = 0.8 * (image - gt).abs().mean() + 0.2 * (1 - ssim(image.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)))
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        optimizers["means"].param_groups[0]["lr"] *= means_decay
        if step % 2000 == 0 or step == a.steps - 1:
            print(f"step {step} loss {loss.item():.4f} N {len(params['means'])} {time.time() - t0:.0f} s", flush=True)

    with torch.no_grad():
        psnrs = [-10 * torch.log10(((render([i])[0][0].clamp(0, 1) - targets[i].float() / 255) ** 2).mean()).item()
                 for i in torch.nonzero(test).flatten().tolist()]
    print(f"held-out images: PSNR {np.mean(psnrs):.2f} dB over {len(psnrs)}", flush=True)

    # Aligned frame: origin = the point closest to all optical axes, +Y = mean camera up.
    with torch.no_grad():
        c2w = torch.linalg.inv(viewmats).cpu().double()
        o, d = c2w[:, :3, 3], c2w[:, :3, 2]
        P = torch.eye(3, dtype=torch.float64)[None] - d[:, :, None] * d[:, None, :]
        focus = torch.linalg.solve(P.sum(0), (P @ o[:, :, None]).sum(0))[:, 0]
        up = -c2w[:, :3, 1].mean(0)
        up /= up.norm()
        x = torch.linalg.cross(up, torch.tensor([0.0, 0, 1], dtype=torch.float64))
        x /= x.norm()
        A = torch.stack([x, up, torch.linalg.cross(x, up)])        # rows: new X, Y, Z in old coordinates
        means = ((params["means"].cpu().double() - focus) @ A.T).float().numpy()
        q = torch.nn.functional.normalize(params["quats"].cpu().double(), dim=-1)
        rot = A @ roma.unitquat_to_rotmat(q[:, [1, 2, 3, 0]])
        quats = roma.rotmat_to_unitquat(rot)[:, [3, 0, 1, 2]].float().numpy()
        c2w_new = c2w.clone()
        c2w_new[:, :3, :3] = A @ c2w[:, :3, :3]
        c2w_new[:, :3, 3] = (o - focus) @ A.T
        f_dc = ((params["colors"].sigmoid().cpu().numpy() - 0.5) / SH_C0).astype(np.float32)
        fields = [("x", means[:, 0]), ("y", means[:, 1]), ("z", means[:, 2]),
                  *[(f"f_dc_{i}", f_dc[:, i]) for i in range(3)], ("opacity", params["opacities"].cpu().numpy()),
                  *[(f"scale_{i}", params["scales"][:, i].cpu().numpy()) for i in range(3)],
                  *[(f"rot_{i}", quats[:, i]) for i in range(4)]]
        vertex = np.empty(len(means), dtype=[(k, "f4") for k, _ in fields])
        for k, v in fields:
            vertex[k] = v
        PlyData([PlyElement.describe(vertex, "vertex")]).write(str(a.out / "splat.ply"))
        np.savez(a.out / "cameras.npz", c2w=c2w_new.float().numpy(), K=Ks.cpu().numpy(), width=W, height=H,
                 names=np.array([n for n, *_ in images]), test=test.numpy())
        cam_dist = c2w_new[:, :3, 3].norm(dim=1)
        summary = {"gaussians": len(means), "steps": a.steps, "heldout_psnr": float(np.mean(psnrs)),
                   "minutes": (time.time() - t0) / 60, "camera_distance_mean": float(cam_dist.mean()),
                   "camera_distance_min": float(cam_dist.min()), "camera_height_mean": float(c2w_new[:, 1, 3].mean())}
        (a.out / "train.json").write_text(json.dumps(summary, indent=1))
        print(summary)


if __name__ == "__main__":
    main()
