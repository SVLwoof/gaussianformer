"""Real-captures figure (fig:real_all): for each region rendered by paper/real/real_scene.py, the best and the worst of
its orbit views by the model's PSNR on the evaluation crop (evaluate.py's crop of the reference, resized to 512 px),
at one input size. Tiles as in paper/eval/tiles.py: reference, gsplat on the input, the model, and |error| x5 of each
in the same color map. Prints the crop and whole-frame PSNR per region. CPU only.

  python -m paper.real.real_tiles --keep 20000 --out figures/real \\
      bonsai=real/bonsai counter=real/counter garden=real/garden kitchen=real/kitchen
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import crop, psnr
from paper.eval.protocol import read_png
from paper.eval.tiles import colormap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("regions", nargs="+", metavar="NAME=DIR", help="output directories of paper.real.real_scene")
    ap.add_argument("--keep", type=int, default=20000, help="input size")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    save = lambda im, path: Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(path)
    rows = []
    for name, d in (r.split("=", 1) for r in a.regions):
        d, views = Path(d), []
        for gt_path in sorted(d.glob("gt_v*.png")):
            v = gt_path.stem.split("_v")[1]
            gt, m, r = read_png(gt_path), read_png(d / f"model_n{a.keep}_v{v}.png"), read_png(d / f"raster_n{a.keep}_v{v}.png")
            c_gt, c_m, c_r = crop([gt, m, r], gt)
            views.append({"scene": name, "view": int(v), "model_crop": psnr(c_m, c_gt), "raster_crop": psnr(c_r, c_gt),
                          "model_frame": psnr(m, gt), "raster_frame": psnr(r, gt), "tiles": (c_gt, c_r, c_m)})
        best, worst = max(views, key=lambda x: x["model_crop"]), min(views, key=lambda x: x["model_crop"])
        for tag, x in (("best", best), ("worst", worst)):
            c_gt, c_r, c_m = x["tiles"]
            for key, im in (("reference", c_gt), ("gsplat", c_r), ("model", c_m),
                            ("error_gsplat", colormap(np.abs(c_r - c_gt).mean(-1) * 5)),
                            ("error_model", colormap(np.abs(c_m - c_gt).mean(-1) * 5))):
                save(im, a.out / f"{name}_{tag}_{key}.png")
        mean = lambda k: np.mean([x[k] for x in views])
        print(f"{name}: crop PSNR model {mean('model_crop'):.2f} / gsplat {mean('raster_crop'):.2f}, frame "
              f"{mean('model_frame'):.2f} / {mean('raster_frame'):.2f}; best view {best['view']} ({best['model_crop']:.2f} / "
              f"{best['raster_crop']:.2f}), worst view {worst['view']} ({worst['model_crop']:.2f} / {worst['raster_crop']:.2f})")
        rows += [{k: v for k, v in x.items() if k != "tiles"} for x in views]
    (a.out / f"real_tiles_n{a.keep}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
