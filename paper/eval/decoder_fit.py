"""The frozen-encoder test (section exp_gap): fine-tune a trained model on the 14 views at distance 1.7 of one
held-out object (no augmentation), either the view decoder only (scene encoder, input layer and register tokens
frozen) or the whole model, with the training loss (log-L1 + 0.5 LPIPS-VGG, background weight 0.05) and AdamW at the
training learning rate. Every 1,000 steps: PSNR and LPIPS (AlexNet) on views 0, 4, 7, 11 on the evaluation crop (the
training images), and gsplat on the pruned input on the same views. If the decoder alone fits the object as well as
the whole model, the scene tokens hold what the decoder needs.

  python -m paper.eval.decoder_fit --mode decoder --object 604 --steps 10000 --out decoder_fit_decoder.jsonl
  python -m paper.eval.decoder_fit --mode full --object 604 --steps 10000 --out decoder_fit_full.jsonl
"""
import argparse
import json
import time
from pathlib import Path

import gsplat
import lpips
import numpy as np
import torch

from evaluate import crop, psnr
from gaussianformer.models.gaussianformer import GaussianFormer
from gaussianformer.pipelines.rendering_pipeline import model_forward
from gaussianformer.utils.cameras import to_gsplat
from gaussianformer.utils.checkpoint import load_checkpoint
from paper.eval.protocol import VIEWS, read_png
from training.dataset import load_gaussians
from training.train import WEIGHT_DECAY, Loss

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default="shahafvl/gaussianformer-v22", help="Hugging Face id, directory or .pt checkpoint")
ap.add_argument("--data", type=Path, default=Path("data/val"))
ap.add_argument("--mode", choices=("decoder", "full"), required=True)
ap.add_argument("--object", type=int, default=604)
ap.add_argument("--steps", type=int, default=10000)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
LR, WARMUP, EVAL, EVAL_VIEWS, MODE, STEPS = 5e-5, 100, 1000, VIEWS, a.mode, a.steps
device = torch.device("cuda")
torch.manual_seed(0)

model = load_checkpoint(Path(a.model))[0] if a.model.endswith(".pt") else GaussianFormer.from_pretrained(a.model)
model.to(device).train()
for name, p in model.named_parameters():
    p.requires_grad_(MODE == "full" or name.startswith("view_transformer."))
params = [p for p in model.parameters() if p.requires_grad]
print(f"{MODE}: {sum(p.numel() for p in params) / 1e6:.1f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
      f"parameters trained, xattn_window={model.config.xattn_window}", flush=True)
optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = Loss(lpips_weight=0.5, bg_weight=0.05).to(device)
lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

SCENE = a.object
name = f"scene_{SCENE:04d}"
g, c2w, fov = load_gaussians(a.data / "h5s" / f"{name}.h5")
c2w, fov = c2w[:14], fov[:14]  # the 14 views at distance 1.7
gt = [read_png(a.data / "renders" / f"{name}_view_{v}.png") for v in range(len(c2w))]
G = torch.from_numpy(g)[None].to(device)
mask = torch.ones(1, G.shape[1], dtype=torch.bool, device=device)
C2W, FOV = torch.from_numpy(c2w).to(device), torch.from_numpy(fov).to(device)
targets = torch.from_numpy(np.stack(gt)).to(device)
with torch.no_grad():  # gsplat on the pruned input, the bar on the same views
    viewmats, Ks = (torch.from_numpy(x).to(device) for x in to_gsplat(c2w[EVAL_VIEWS]))
    raster = gsplat.rasterization(means=G[0, :, :3], quats=G[0, :, 6:10], scales=G[0, :, 3:6], opacities=G[0, :, 13],
                                  colors=G[0, :, 10:13], viewmats=viewmats, Ks=Ks, width=512, height=512, sh_degree=None,
                                  eps2d=0.3, render_mode="RGB", near_plane=0.01, packed=True)[0].clamp(0, 1).cpu().numpy()
chw = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].to(device) * 2 - 1


def evaluate(step: int) -> dict:
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred = model_forward(model, G, mask, C2W[EVAL_VIEWS][None], FOV[EVAL_VIEWS][None], 512, tf32_view=True)
    model.train()
    img = (10.0 ** pred[0].float() - 1.0).clamp(0, 1).cpu().numpy()
    row = {"step": step, "mode": MODE, "scene": SCENE, "psnr": [], "lpips": [], "raster_psnr": []}
    for j, v in enumerate(EVAL_VIEWS):
        c_gt, c_raster, c_model = crop([gt[v], raster[j], img[j]], gt[v])
        row["psnr"].append(psnr(c_model, c_gt)); row["raster_psnr"].append(psnr(c_raster, c_gt))
        with torch.no_grad():
            row["lpips"].append(lpips_fn(chw(c_model), chw(c_gt)).item())
    row.update({k + "_mean": float(np.mean(row[k])) for k in ("psnr", "lpips", "raster_psnr")})
    print(f"step {step}: PSNR {row['psnr_mean']:.2f} dB, LPIPS {row['lpips_mean']:.4f} (gsplat on input "
          f"{row['raster_psnr_mean']:.2f} dB) [{time.strftime('%H:%M')}]", flush=True)
    return row


rows = [evaluate(0)]
order = torch.Generator().manual_seed(0)
for step in range(1, STEPS + 1):
    v = int(torch.randint(len(c2w), (1,), generator=order))
    for group in optimizer.param_groups:
        group["lr"] = LR * min(1.0, step / WARMUP)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred = model_forward(model, G, mask, C2W[[v]][None], FOV[[v]][None], 512, tf32_view=True)
    loss = loss_fn(pred, targets[[v]])[0]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % EVAL == 0 or step == STEPS:
        rows.append(evaluate(step))
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
