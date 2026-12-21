"""Draw the training dashboard for one or more runs.

Usage:
    python scripts/plot.py out/mlp                                # -> out/mlp/training.png
    python scripts/plot.py out/mlp_seed0 out/mlp_seed1 --out seeds.png   # compare runs, one colour each

Training already redraws out_dir/training.png at every validation step; this is for redrawing or comparing.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from align.plotting import plot_runs  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders (train.out_dir)")
    parser.add_argument("--out", type=Path, default=None, help="default: <first run>/training.png")
    args = parser.parse_args()
    out = args.out or args.runs[0] / "training.png"
    plot_runs(args.runs, out)
    print(f"-> {out}")
