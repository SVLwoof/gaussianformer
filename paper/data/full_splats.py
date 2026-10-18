"""The full (unpruned) splats of the evaluation objects, normalized as by data/prepare.py, for the scripts that render
new cameras of them (generalization, camera path, teaser, cost). Writes <out>/scene_NNNN.h5 with the Gaussian fields
of data/prepare.py's inputs plus the 28 cameras. Resumable.

  python -m paper.data.full_splats --split data/splits/val.json --objects data/splits/heldout300.json \\
      --out data/val/full_h5s
"""
import argparse
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from huggingface_hub import hf_hub_download

from data.prepare import REPO
from gaussianformer.splat import normalize, read_ply
from gaussianformer.utils.cameras import FOV, all_views


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", type=Path, default=Path("data/splits/val.json"), help="split file: [{scene, chunk, uid}]")
    ap.add_argument("--objects", type=Path, default=Path("data/splits/heldout300.json"), help="JSON list of indices")
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects")
    ap.add_argument("--out", type=Path, default=Path("data/val/full_h5s"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wanted = json.loads(a.objects.read_text())[:a.limit]
    split = {o["scene"]: o for o in json.loads(a.split.read_text())}
    by_chunk = defaultdict(list)
    for s in wanted:
        if not (a.out / f"scene_{s:04d}.h5").exists():
            by_chunk[split[s]["chunk"]].append(split[s])
    c2w = all_views()
    for chunk in sorted(by_chunk):
        with zipfile.ZipFile(hf_hub_download(REPO, f"{chunk}.zip", repo_type="dataset")) as zf:
            for o in by_chunk[chunk]:
                g = normalize(read_ply(zf.read(f"{chunk}/{o['uid']}/ckpts/point_cloud_15000.ply")), up="z")
                tmp = a.out / f"scene_{o['scene']:04d}.h5.tmp"
                with h5py.File(tmp, "w") as f:
                    for k in ("means", "scales", "rotations", "colors"):
                        f.create_dataset(k, data=g[k])
                    f.create_dataset("opacities", data=g["opacities"][:, None])
                    f.create_dataset("c2w", data=c2w)
                    f.create_dataset("fov", data=np.full(len(c2w), FOV, np.float32))
                os.replace(tmp, a.out / f"scene_{o['scene']:04d}.h5")
        print(f"chunk {chunk}: {len(by_chunk[chunk])} objects", flush=True)


if __name__ == "__main__":
    main()
