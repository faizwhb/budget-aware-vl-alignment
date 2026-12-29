"""Result 1, recall by collection size: caption -> photo recall falls as the collection grows.

Usage:
    python scripts/sail_coco.py              # once: encodes COCO test with DINOv2-L and GTE-large
    python scripts/sail_recall_by_size.py    # -> results/sail/recall_by_size.json, figures/recall_by_size.png

Each collection holds the caption's own photo plus n - 1 other photos drawn at random from the 5,000 Karpathy test
photos. Recall is the exact average over all such collections (hypergeometric), not a sample, over all 25,000
captions. Before: no layer (DINOv2-L CLS against GTE's first token). After: SAIL's trained layer.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.evaluation.retrieval import caption_to_photo_ranks, recall_by_collection_size  # noqa: E402
from align.model.sail import load_sail  # noqa: E402

FEATURES, OUT, FIGURE = ROOT / "results/sail/features_test.pt", ROOT / "results/sail", ROOT / "figures/recall_by_size.png"
SIZES = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
INK, SOFT, GRID, AFTER, BEFORE = "#12141d", "#565b6e", "#dfe2ec", "#2347e0", "#8b8f9e"


@torch.no_grad()
def recall_curves(device: str) -> dict:
    image, text = (x.to(device) for x in torch.load(FEATURES, weights_only=True))
    sail = load_sail().to(device)
    spaces = {"before": (F.normalize(image[:, :1024], dim=-1), F.normalize(text, dim=-1)),
              "after": (sail.encode_image(image), sail.encode_text(text))}
    curves = {"sizes": SIZES}
    for when, (v, t) in spaces.items():
        ranks = caption_to_photo_ranks(v @ t.T)  # ties count as misses
        curves[when] = {f"R@{k}": recall_by_collection_size(ranks, len(v), SIZES, k) for k in (1, 10)}
    return curves


def draw(curves: dict, path: Path):
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 13, "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                         "savefig.facecolor": "white", "savefig.dpi": 160})
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    sizes = curves["sizes"]
    # when, metric, colour, dash, vertical nudge of the end label (points)
    for when, metric, colour, dash, dy in (("after", "R@10", AFTER, "-", 0), ("after", "R@1", AFTER, (0, (5, 2)), 0),
                                           ("before", "R@10", BEFORE, "-", 23), ("before", "R@1", BEFORE, (0, (5, 2)), 3)):
        y = curves[when][metric]
        ax.plot(sizes, y, color=colour, lw=2.5, ls=dash, zorder=3, clip_on=False)
        ax.plot(sizes, y, color=colour, lw=0, marker="o", ms=8, mec="white", mew=1.5, clip_on=False, zorder=4)
        end = f"{y[-1]:.0f}%" if when == "after" else f"{y[-1]:.1g}%"
        ax.annotate(f"{when.capitalize()} {metric}: {end}", (sizes[-1], y[-1]), (13, dy), textcoords="offset points",
                    va="center", weight="bold", annotation_clip=False)
    ax.set_xscale("log"), ax.set_xlim(10, 5000), ax.set_ylim(0, 103)
    ax.set_xticks([10, 100, 1000, 5000], ["10", "100", "1,000", "5,000"]), ax.minorticks_off()
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("photos searched: the ground-truth photo + random others (log scale)"), ax.set_ylabel("recall")
    ax.grid(axis="y", color=GRID, lw=1), ax.set_axisbelow(True), ax.tick_params(length=0, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path), plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not FEATURES.exists():
        sys.exit(f"error: {FEATURES} missing; run python scripts/sail_coco.py first")
    curves = recall_curves(args.device)
    (OUT / "recall_by_size.json").write_text(json.dumps(curves, indent=1))
    draw(curves, FIGURE)
    print(json.dumps(curves, indent=1), f"\n-> {FIGURE}")


if __name__ == "__main__":
    main()
