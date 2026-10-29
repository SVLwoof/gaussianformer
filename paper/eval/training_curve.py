"""Training-curve figure data (fig:training_curve): the validation loss of a training/train.py run over its steps,
from the run's log ("step N: validation loss X (L1 Y, LPIPS Z)"), as a pgfplots table with the step in thousands.
Several logs (a run resumed in pieces) are read in order, and a later value at the same step replaces an earlier one.

  python -m paper.eval.training_curve logs/4_main.log --out figures/data/v22_val.dat
"""
import argparse
import re
from pathlib import Path

LINE = re.compile(r"step (\d+): validation loss ([\d.]+) \(L1 ([\d.]+), LPIPS ([\d.]+)\)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    points = {}
    for log in a.logs:
        for m in LINE.finditer(log.read_text()):
            points[int(m[1])] = m.groups()[1:]
    lines = ["step total logl1 lpips"] + [f"{s / 1000:g} {' '.join(v)}" for s, v in sorted(points.items())]
    a.out.write_text("\n".join(lines) + "\n")
    print(f"{len(points)} validation points, last at step {max(points)}: {points[max(points)][0]}")


if __name__ == "__main__":
    main()
