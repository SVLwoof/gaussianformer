"""Training directories for the ablations, made of symbolic links into a prepared split (data/prepare.py), in the
layout training/train.py reads (h5s/, renders/):

  subset   the objects of --objects; a list shorter than --epoch is repeated round-robin up to --epoch entries,
           named scene_50000, scene_50001, ..., so that an epoch of training/train.py (one view of every entry) has
           about the same length for every N
  views    only the renders of --views (e.g. 0-13, the 14 views at distance 1.7 of the early stages); the inputs keep
           all cameras, and training/train.py uses only views that have a render

  python -m paper.data.make_subset --data data/train --objects paper/splits/n10.json --out data/ablations/n10
  python -m paper.data.make_subset --data data/train --views 0-13 --out data/ablations/train_r17
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

FIRST_COPY = 50000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/train"), help="directory with h5s/ and renders/")
    ap.add_argument("--objects", type=Path, default=None, help="JSON list of object indices (default: all)")
    ap.add_argument("--epoch", type=int, default=1000, help="repeat a shorter list up to this many entries")
    ap.add_argument("--views", default=None, help="range of views to keep, e.g. 0-13 (default: all)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    h5s, renders = (a.data / "h5s").resolve(), (a.data / "renders").resolve()
    lo, hi = (int(x) for x in a.views.split("-")) if a.views else (0, 10 ** 9)
    views = defaultdict(list)  # one directory listing instead of a stat per view
    for f in os.listdir(renders):
        scene, _, v = f.removesuffix(".png").rpartition("_view_")
        if lo <= int(v) <= hi:
            views[scene].append(f)
    if a.objects:
        scenes = json.loads(a.objects.read_text())
    else:
        scenes = sorted(int(f.removesuffix(".h5").split("_")[1]) for f in os.listdir(h5s) if f.endswith(".h5"))
    if len(scenes) >= a.epoch:
        entries = [(f"scene_{s:04d}", s) for s in scenes]
    else:
        entries = [(f"scene_{FIRST_COPY + k}", scenes[k % len(scenes)]) for k in range(a.epoch)]

    (a.out / "h5s").mkdir(parents=True, exist_ok=True)
    (a.out / "renders").mkdir(parents=True, exist_ok=True)
    have = set(os.listdir(a.out / "h5s")) | set(os.listdir(a.out / "renders"))
    n_views = 0
    for name, s in entries:
        src = f"scene_{s:04d}"
        if f"{name}.h5" not in have:
            os.symlink(h5s / f"{src}.h5", a.out / "h5s" / f"{name}.h5")
        for f in views[src]:
            link = f.replace(src, name, 1)
            if link not in have:
                os.symlink(renders / f, a.out / "renders" / link)
            n_views += 1
    print(f"{a.out}: {len(entries)} entries of {len(set(scenes))} objects, {n_views} views")


if __name__ == "__main__":
    main()
