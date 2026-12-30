"""Figures for Result 1, drawn from results/sail/figure_data.json (written by scripts/sail_coco.py) and the COCO photos.

Usage:
    python scripts/sail_figures.py      # -> figures/search.gif, search.png, search_<topic>.jpg, shared_line.png

Only openly licensed photos are shown (CC BY 2.0, CC BY-SA 2.0, no known copyright): see align/data/coco.py.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.coco import PhotoReader, karpathy_split  # noqa: E402

DATA, OUT = ROOT / "results/sail/figure_data.json", ROOT / "figures"
INK, SOFT, GRID = "#12141d", "#565b6e", "#dfe2ec"
AFTER, BEFORE, HIT, ANIMAL, VEHICLE = "#2347e0", "#8b8f9e", "#ffc400", "#d9480f", "#0b7285"
SPACES = {"before": "no layer", "after": "trained layer"}
plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "savefig.facecolor": "white", "savefig.dpi": 160})


def bare(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


class Thumbnails:
    """Square 300 x 300 crops of test photos, read once each"""

    def __init__(self):
        self.files, self.read, self.cache = karpathy_split("test").files, PhotoReader(), {}

    def __call__(self, i: int) -> Image.Image:
        if i not in self.cache:
            self.cache[i] = ImageOps.fit(self.read(self.files[i]), (300, 300), Image.LANCZOS)
        return self.cache[i]


def search(searches, photos, collection, path=None, k=4, hide_after=False):
    """The top k photos for each caption, before and after. Returns the image if no path is given."""
    S, G, LEFT, MID, STEP = 1.42, .08, .3, .55, 2.4  # inches: photo, gap, margin, middle gap, row height
    side = k * S + (k - 1) * G
    W, H = 2 * LEFT + 2 * side + MID, .75 + len(searches) * STEP + .1
    fig = plt.figure(figsize=(W, H))
    x0 = {"before": LEFT, "after": LEFT + side + MID}
    for when, x in x0.items():
        fig.text(x / W, (H - .35) / H, f"{when.capitalize()} alignment", fontsize=17, weight="bold", va="center")
    for r, s in enumerate(searches):
        top = H - .75 - r * STEP
        fig.text(LEFT / W, (top - .12) / H, f"“{s['caption'].rstrip('. ')}”", fontsize=14, va="center")
        for when, x in x0.items():
            result = s[SPACES[when]]
            for c, i in enumerate(result["top 4"]):
                ax = fig.add_axes([(x + c * (S + G)) / W, (top - .36 - S) / H, S / W, S / H])
                bare(ax)
                if hide_after and when == "after":
                    ax.set_facecolor("#eef0f6")
                    continue
                ax.imshow(photos(i))
                if i == s["photo"]:
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=HIT, lw=9))
                    ax.text(.03, .035, "its own photo", transform=ax.transAxes, fontsize=9.5, weight="bold",
                            bbox=dict(fc=HIT, ec="none", pad=2.5))
            if not (hide_after and when == "after"):
                fig.text(x / W, (top - .36 - S - .17) / H, f"Its own photo ranks {result['rank of its own photo']:,} of {collection:,}",
                         fontsize=11.5, color=SOFT, va="center")
    if path:
        fig.savefig(path, **({"pil_kwargs": {"quality": 88}} if path.suffix == ".jpg" else {}))
        return plt.close(fig)
    fig.set_dpi(88), fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def search_gif(searches, photos, collection, path):
    """Each caption twice: first "before" alone, then "after" appears beside it."""
    frames = [search([s], photos, collection, hide_after=h) for s in searches for h in (True, False)]
    frames = [f.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[1600, 3400] * len(searches), loop=0, optimize=False)


def shared_line(line, path):
    """Where test photos fall relative to a line fitted on captions only: animal photos should land left."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    for ax, when in zip(axes, ("before", "after")):
        p = line[SPACES[when]]["photos"]
        x = (np.arange(len(p["animal"])) + .5) / len(p["animal"])
        for kind, colour in (("animal", ANIMAL), ("vehicle", VEHICLE)):
            ax.fill_between(x, p[kind], color=colour, alpha=.2, lw=0), ax.plot(x, p[kind], color=colour, lw=2.2)
        top = max(p["animal"] + p["vehicle"])
        ax.axvline(.5, color=INK, lw=1.5, ls=(0, (6, 4)))
        ax.set_xlim(0, 1), ax.set_ylim(0, top * 1.2), bare(ax)
        ax.axhline(0, color=GRID, lw=2)
        ax.set_title(f"{when.capitalize()}: {p['correct side']:.0f}% of photos on the correct side", loc="left", fontsize=15, weight="bold")
        ax.text(0, -.03, "text says animal", transform=ax.transAxes, va="top", color=SOFT)
        ax.text(1, -.03, "text says vehicle", transform=ax.transAxes, va="top", ha="right", color=SOFT)
        if when == "after":
            for kind in ("animal", "vehicle"):
                i = int(np.argmax(p[kind]))
                ax.text(x[i], p[kind][i] + top * .05, f"{kind} photos", ha="center", weight="bold")
        else:
            ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, c=c, label=f"{k} photos")
                               for k, c in (("animal", ANIMAL), ("vehicle", VEHICLE))],
                      loc="upper left", frameon=False, handletextpad=.2, borderaxespad=0)
    fig.savefig(path), plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data, photos = json.loads(DATA.read_text()), Thumbnails()
    searches, collection = data["searches"], data["collection"]
    search(searches[:3], photos, collection, OUT / "search.png")  # the first three drawn, so a miss stays in
    search_gif(searches, photos, collection, OUT / "search.gif")
    for s in searches:
        search([s], photos, collection, OUT / f"search_{s['topic']}.jpg")
    shared_line(data["line"], OUT / "shared_line.png")
    print(f"-> {OUT}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
