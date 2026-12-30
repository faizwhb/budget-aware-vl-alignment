"""Result 3: our frozen pair on COCO, before training and after every training run.

Usage:
    python scripts/ours_coco.py              # -> results/ours/coco.json, figures/{runs,text_encoders,budget}.png
    python scripts/ours_coco.py --figure     # redraw the figures only

    photo   -> DINOv2-B       (frozen) -> CLS + patch mean (1536,) -> our image MLP -> (512,)
    caption -> EmbeddingGemma (frozen) -> sentence embedding (768,) -> our text MLP  -> (512,)

Before training (no layer): DINOv2-B's CLS token (768,) against EmbeddingGemma's output (768,). Same size, so cosine
works; mutual kNN@10 and CKA show whether the two spaces already agree on which items are similar.
After: every run in out/<experiment>/seed<n>/best.pt (scripts/experiments.py), searched on COCO Karpathy test
(5,000 photos, 25,000 captions), with ties counted as misses. The best checkpoint of each run was chosen on CC3M
validation during training; COCO is never used to choose.
Each run is evaluated with the text encoder it was trained on (EmbeddingGemma, GTE-large or Qwen3). Every R@K comes
with a 95% bootstrap interval over the 5,000 photos (a photo's 5 captions are resampled together).
Both towers run once on COCO; their outputs are saved in results/ours/features_{val,test}.pt (and, for another text
encoder, its caption features in results/ours/features_{val,test}.<encoder>.pt).
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.coco import PhotoReader, karpathy_split  # noqa: E402
from align.encoders import DEFAULT_TEXT_ENCODER, TEXT_ENCODERS, ImageEncoder, TextEncoder, text_encoder_for, towers  # noqa: E402
from align.evaluation.retrieval import coco_recall, coco_recall_ci  # noqa: E402
from align.evaluation.similarity import cka, mutual_knn  # noqa: E402
from align.training.checkpoint import load_checkpoint, model_from_checkpoint  # noqa: E402

OUT, FIGURES = ROOT / "results/ours", ROOT / "figures"
FIGURE = FIGURES / "runs.png"
SAIL_COCO = ROOT / "results/sail/coco.json"  # from scripts/sail_coco.py, for the reference line


def features(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(5000, 1536) photo features, (25000, 768) caption features; encoded once, then read from disk"""
    path = OUT / f"features_{split}.pt"
    if not path.exists():
        data, read = karpathy_split(split), PhotoReader()
        image = ImageEncoder()([read(f) for f in data.files]).half()
        text = TextEncoder()(data.captions)
        assert image.shape == (5000, 1536) and text.shape == (25000, 768)
        torch.save({"image": image, "text": text}, path)
    d = torch.load(path, weights_only=True)
    return d["image"].cuda().float(), d["text"].cuda().float()


def caption_features(split: str, text_encoder: str) -> torch.Tensor:
    """(25000, dim) caption features from any of the text encoders; encoded once, then read from disk"""
    if text_encoder == DEFAULT_TEXT_ENCODER:
        return features(split)[1]
    path = OUT / f"features_{split}.{text_encoder}.pt"
    if not path.exists():
        encoder = TEXT_ENCODERS[text_encoder]()
        torch.save({"text": encoder(karpathy_split(split).captions).half()}, path)
        del encoder
        torch.cuda.empty_cache()
    return torch.load(path, weights_only=True)["text"].cuda().float()


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    image, text = features("test")
    cls, sentence = F.normalize(image[:, :768], dim=-1), F.normalize(text, dim=-1)
    results = {"no layer": coco_recall(cls, sentence) | {
        "mutual kNN@10 (first caption)": round(mutual_knn(cls, sentence[::5]), 4), "chance mutual kNN@10": round(10 / 4999, 4),
        "CKA (first caption)": round(cka(cls, sentence[::5]), 4)}, "runs": defaultdict(dict)}
    runs = [p for p in sorted((ROOT / "out").glob("*/seed*/best.pt")) if p.parent.parent.name[:2] in ("e1", "e2", "e3", "t_", "b_")]
    for path in runs:
        ckpt = load_checkpoint(path, "cuda")
        model = model_from_checkpoint(ckpt).cuda().eval()
        text_encoder = text_encoder_for(ckpt.get("towers", towers()))
        v, t = model.encode_image(image), model.encode_text(caption_features("test", text_encoder))
        m = ckpt["metrics"]
        results["runs"][path.parent.parent.name][path.parent.name] = {
            "text encoder": text_encoder, "trained numbers": model.num_params(), "best step": ckpt["step"],
            "CC3M validation R@1 (mean of both directions)": round(50 * (m["i2t_R@1"] + m["t2i_R@1"]), 2),
            **coco_recall(v, t), **coco_recall_ci(v, t)}
        print(path, results["runs"][path.parent.parent.name][path.parent.name], flush=True)
    (OUT / "coco.json").write_text(json.dumps(results, indent=1))
    draw_all(results)


EXPERIMENTS = [  # (run, label, group)
    ("e1_baseline", "All of CC3M, original captions", "Exp 1"),
    ("e2_original", "Original captions", "Exp 2: which captions?"),
    ("e2_instructblip", "InstructBLIP captions only", "Exp 2: which captions?"),
    ("e2_both", "Original + InstructBLIP", "Exp 2: which captions?"),
    ("e3_batch1024", "Batch 1,024", "Exp 3: what else matters?"),
    ("e3_batch16384", "Batch 16,384", "Exp 3: what else matters?"),
    ("e3_steps3000", "3,000 steps", "Exp 3: what else matters?"),
    ("e3_embed256", "Shared space 256-d", "Exp 3: what else matters?"),
    ("e3_embed1024", "Shared space 1,024-d", "Exp 3: what else matters?"),
    ("e3_cleaned", "Cleaned data (52.5% of pairs)", "Exp 3: what else matters?"),
    ("e3_random_control", "Random 52.5% (control)", "Exp 3: what else matters?"),
]


def draw(results: dict, path: Path):
    """COCO R@1 per run, both directions: one dot per seed, a bar for their mean"""
    INK, SOFT, GRID, I2T, T2I = "#12141d", "#565b6e", "#dfe2ec", "#2347e0", "#0b7285"
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": SOFT, "savefig.facecolor": "white", "savefig.dpi": 160})
    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")
    y, ticks, heads, group = 0, [], [], None
    for run, label, g in EXPERIMENTS:
        if g != group:
            heads.append((y, g))
            group, y = g, y + 1
        seeds = results["runs"][run]
        for offset, key, colour in ((-.18, "photo -> caption R@1", I2T), (.18, "caption -> photo R@1", T2I)):
            values = [s[key] for s in seeds.values()]
            ax.barh(y + offset, np.mean(values), height=.34, color=colour, alpha=.85)
            ax.scatter(values, [y + offset] * len(values), s=14, color=INK, zorder=3)
            ax.text(max(values) + .8, y + offset, f"{np.mean(values):.2f}", va="center", fontsize=10.5)  # the mean, past every dot
        ticks.append((y, label + (f" ({len(seeds)} seeds)" if len(seeds) > 1 else "")))
        y += 1
    for h, title in heads:
        ax.text(-.01, h, title, weight="bold", ha="right", va="center", transform=ax.get_yaxis_transform())
    sail = json.loads(SAIL_COCO.read_text())["search"]["trained layer"] if SAIL_COCO.exists() else None
    if sail:
        for key, colour in (("photo -> caption R@1", I2T), ("caption -> photo R@1", T2I)):
            ax.axvline(sail[key], color=colour, ls="--", lw=1.2)
        ax.text(sail["photo -> caption R@1"] + .5, -1.0, "SAIL, for reference\n(dashed, same colours)", color=SOFT, fontsize=10.5, va="center")
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]), ax.set_ylim(y - .4, -1.6)
    ax.set_xlim(0, 60), ax.set_xlabel("COCO Karpathy test R@1 (%): 5,000 photos, 25,000 captions; dots are seeds")
    ax.legend(handles=[Patch(color=I2T, label="photo → caption"), Patch(color=T2I, label="caption → photo")],
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.grid(axis="x", color=GRID, lw=1), ax.set_axisbelow(True), ax.tick_params(length=0, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path), plt.close(fig)


def style(ax, GRID="#dfe2ec"):
    ax.grid(color=GRID, lw=1), ax.set_axisbelow(True), ax.tick_params(length=0, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)


def draw_text_encoders(results: dict, path: Path):
    """Exp 1 recipe, three text sides: COCO R@1 with every seed, and the 95% interval of each seed's number"""
    runs = [("e1_baseline", "EmbeddingGemma\n(sentence embedding, 300M)"), ("t_gte", "GTE-large\n(sentence embedding, 434M; SAIL's)"),
            ("t_qwen3emb", "Qwen3-Embedding-0.6B\n(sentence embedding, 596M)")]  # t_qwen3 (the plain base model) stays in coco.json only
    runs = [(r, label) for r, label in runs if r in results["runs"]]
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for k, (key, colour, name) in enumerate((("photo -> caption R@1", "#2347e0", "photo → caption"), ("caption -> photo R@1", "#0b7285", "caption → photo"))):
        for i, (run, _) in enumerate(runs):
            seeds = list(results["runs"][run].values())
            y = i + (k - .5) * .32
            for j, s in enumerate(seeds):
                lo, hi = s[key + " 95% CI"]
                ax.plot([lo, hi], [y + (j - 1) * .07] * 2, color=colour, lw=2, alpha=.5)
                ax.scatter(s[key], y + (j - 1) * .07, color=colour, s=22, zorder=3, label=name if i == j == 0 else None)
            mean = np.mean([s[key] for s in seeds])
            ax.text(max(s[key + " 95% CI"][1] for s in seeds) + .4, y, f"{mean:.2f}", va="center", fontsize=11)
    ax.set_yticks(range(len(runs)), [label for _, label in runs]), ax.invert_yaxis()
    ax.set_xlabel("COCO R@1 (%), each seed with its 95% interval")
    ax.set_title("Which text encoder? Same photos, same layer, same data", loc="left", weight="bold", fontsize=14)
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    fig.savefig(path), plt.close(fig)


def draw_budget(results: dict, path: Path):
    """COCO R@1 against how much data (left) and how big a layer (right); everything else as Exp 1, seed 0"""
    runs = results["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, layout="constrained")
    data = [(p, f"b_data{p}") for p in (10, 25, 50)] + [(100, "e1_baseline")]
    width = [(w, f"b_width{w}") for w in (512, 1024)] + [(2048, "e1_baseline")] + [(w, f"b_width{w}") for w in (8192, 32768)]
    for ax, points, x_of, xlabel in ((axes[0], data, lambda p, r: 2_905_954 * p / 100, "training pairs (log scale)"),
                                     (axes[1], width, lambda w, r: r["trained numbers"], "trained numbers in the layer (log scale)")):
        points = [(v, runs[name]["seed0"]) for v, name in points if name in runs and "seed0" in runs[name]]
        for key, colour, name in (("photo -> caption R@1", "#2347e0", "photo → caption"), ("caption -> photo R@1", "#0b7285", "caption → photo")):
            x = [x_of(v, r) for v, r in points]
            ax.plot(x, [r[key] for _, r in points], color=colour, lw=2.2, marker="o", label=name)
            ax.fill_between(x, [r[key + " 95% CI"][0] for _, r in points], [r[key + " 95% CI"][1] for _, r in points], color=colour, alpha=.15, lw=0)
        ax.set_xscale("log"), ax.set_xlabel(xlabel)
        style(ax)
    axes[0].set_ylabel("COCO R@1 (%)")
    axes[0].set_title("More data", loc="left", weight="bold", fontsize=14)
    axes[1].set_title("A bigger layer (ours: 6.8M; SAIL's size: 109M)", loc="left", weight="bold", fontsize=14)
    axes[0].legend(frameon=False, loc="lower right")
    fig.savefig(path), plt.close(fig)


def draw_all(results: dict):
    draw(results, FIGURE)
    if "t_gte" in results["runs"] or "t_qwen3emb" in results["runs"]:
        draw_text_encoders(results, FIGURES / "text_encoders.png")
    if any(r.startswith("b_") for r in results["runs"]):
        draw_budget(results, FIGURES / "budget.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figure", action="store_true", help="redraw the figures from results/ours/coco.json, no evaluation")
    if parser.parse_args().figure:
        draw_all(json.loads((OUT / "coco.json").read_text()))
    else:
        main()
