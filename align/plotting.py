"""Training dashboard: one figure with every number from train.csv and val.csv, drawn from a run folder.

Each panel answers one question (see align/training/diagnostics.py). Several runs can share one figure, one colour each.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, GRID = "#12141d", "#565b6e", "#dfe2ec"
COLOURS = ["#2347e0", "#e8590c", "#0b7285", "#c2255c", "#5f3dc4", "#2b8a3e"]  # one per run

# (title, file, [(column, label)], log scale, what to look for)
PANELS = [
    ("Loss", "both", [("loss", "train"), ("val:loss", "validation")], False,
     "Should fall. Validation rising while train falls: memorising"),
    ("Validation search, R@1", "val", [("i2t_R@1", "image -> text"), ("t2i_R@1", "text -> image")], False,
     "The number we pick checkpoints by"),
    ("In-batch accuracy", "train", [("batch_acc_i2t", "image -> text"), ("batch_acc_t2i", "text -> image")], False,
     "True partner is the best match in its batch"),
    ("Logits: true vs wrong pairs", "train", [("logit_match", "true pairs"), ("logit_mismatch", "wrong pairs")], False,
     "Training pushes these apart"),
    ("Gradient norm (before clipping)", "train", [("grad_norm_total", "total"), ("grad_norm_image", "image MLP"),
                                                   ("grad_norm_text", "text MLP"), ("grad_norm_temperature", "temperature"),
                                                   ("grad_norm_bias", "bias")], True,
     "Spikes: unstable. One part far smaller: it is barely learning"),
    ("Steps that were clipped", "train", [("clipped", "share, last 10 logs")], False,
     "Near 1 for long: learning rate probably too high"),
    ("Temperature t", "train", [("temperature", "t")], False, "Grows as the model gets more confident"),
    ("Bias b", "train", [("bias", "b")], False, "Settles near the log-odds of a true pair"),
    ("Modality gap", "val", [("modality_gap", "distance between averages")], False,
     "Images and texts in separate clouds; 0 = overlapping"),
    ("Dimensions in use (of 512)", "val", [("rank_image", "image"), ("rank_text", "text")], False,
     "Falling towards 1: embeddings collapsing"),
    ("Weight size", "train", [("weight_norm_image", "image MLP"), ("weight_norm_text", "text MLP")], False,
     "Steady growth with no gain: too little weight decay"),
    ("Learning rate", "train", [("lr", "lr")], False, "Warmup, then cosine decay"),
]


def read_csv(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in (rows[0] if rows else {})}


def smooth(values: list[float], window: int = 10) -> list[float]:
    """Running mean over the last `window` points, so a noisy line shows its trend."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v - (values[i - window] if i >= window else 0.0)
        out.append(total / min(i + 1, window))
    return out


def plot_runs(run_dirs: list[Path], out_path: Path, title: str | None = None):
    runs = [(Path(d), read_csv(Path(d) / "train.csv"), read_csv(Path(d) / "val.csv")) for d in run_dirs]
    fig, axes = plt.subplots(3, 4, figsize=(20, 12.5), layout="constrained")
    styles = ["-", "--", ":", "-.", (0, (1, 3))]
    for ax, (name, source, series, log, hint) in zip(axes.flat, PANELS):
        for r, (run, train, val) in enumerate(runs):
            colour = COLOURS[r % len(COLOURS)]
            for s, (column, label) in enumerate(series):
                data = val if column.startswith("val:") or source == "val" else train
                column = column.removeprefix("val:")
                if column not in data:
                    continue
                y = smooth(data[column]) if column == "clipped" else data[column]
                name_part = f"{run.name}: " if len(runs) > 1 else ""
                ax.plot(data["step"], y, linestyle=styles[s % len(styles)], color=colour if len(runs) > 1 else COLOURS[s], lw=2,
                        label=name_part + label, marker="o" if source == "val" or column == "loss" and data is val else None, ms=3)
        ax.text(0, 1.01, hint, transform=ax.transAxes, fontsize=8.5, color=SOFT, va="bottom")
        ax.set_title(name + "\n", loc="left", fontsize=12, weight="bold", color=INK)
        if log:
            ax.set_yscale("log")
        if "R@1" in name or "accuracy" in name or "clipped" in name:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=SOFT, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("step", color=SOFT, fontsize=9)
        if ax.lines:
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle(title or ", ".join(run.name for run, *_ in runs), x=0.01, ha="left", fontsize=16, weight="bold", color=INK)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
