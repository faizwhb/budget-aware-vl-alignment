"""Result 5: does an image show what its text says? Judging generated images and edited photos.

Usage:
    python scripts/judge_images.py                  # -> results/judging/{generated,edits}.json, figures/{generated,edits}.png
    python scripts/judge_images.py --scale 1000     # the 1,000 sample -> the same names with _1000
    python scripts/judge_images.py --figures        # redraw the figures from the saved results (add --scale 1000)

Judges (align/judges.py): ours (best run by CC3M validation), our towers with no layer, SAIL, CLIP ViT-B/32, SigLIP B/16.
Generated images (scripts/generate.py images), against the real COCO photos of the same 250 captions:
    R@1, both ways                 does the image find its own prompt, and the prompt its image? Ties count as misses.
                                   Among all prompts of the sample, and (for 1,000) the exact average over every
                                   collection of 250 that holds the own prompt, so it compares with the 250 sample.
    mean cosine with its prompt    comparable within one judge only
    beats a wrong prompt           more similar to its own prompt than to another image's (the next one in the list)
Edited photos (scripts/generate.py edits):
    edit happened   the edited photo is closer to the new caption than to the old one
    control         the same test on the unedited photo; should be low. A judge that says "edited" here is broken.
    kept the rest   DINOv2-B similarity (CLS + patch mean) between the unedited and the edited photo, 1 = identical
Every percentage comes with a 95% bootstrap interval over the images or edits.
Every judge's embeddings of every image and text are saved in results/judging/raw<_1000>/<judge>.pt, so any number
can be recomputed, and any example looked up, without running a judge again.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.coco import PhotoReader  # noqa: E402
from align.encoders import ImageEncoder  # noqa: E402
from align.evaluation.bootstrap import percent_ci  # noqa: E402
from align.judges import OURS_CHECKPOINT, load_judge  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

SAMPLES, GENERATED, EDITED = ROOT / "data/samples", ROOT / "data/generated", ROOT / "data/edited"
OUT, FIGURES = ROOT / "results/judging", ROOT / "figures"
JUDGES = ["ours", "no layer", "sail", "clip", "siglip"]
LABELS = {"ours": "Ours", "no layer": "No layer (our towers)", "sail": "SAIL", "clip": "CLIP ViT-B/32", "siglip": "SigLIP B/16"}
GENERATORS = ["flux", "qwen"]


def load_generated(suffix: str = ""):
    """{"real COCO photo" | "flux" | "qwen": images}, prompts; only prompts every generator finished"""
    items = json.loads((SAMPLES / f"generation{suffix}.json").read_text())["items"]
    items = [x for x in items if all((GENERATED / g / f"{x['coco_test_index']}.jpg").exists() for g in GENERATORS)]
    read = PhotoReader()
    images = {"real COCO photo": [read(x["file"]) for x in items]}
    images |= {g: [Image.open(GENERATED / g / f"{x['coco_test_index']}.jpg").convert("RGB") for x in items] for g in GENERATORS}
    return images, [x["prompt"] for x in items], items


def load_edits(suffix: str = ""):
    """{"source" | "flux" | "qwen": images}, the edit records; only edits every editor finished"""
    items = json.loads((SAMPLES / f"edits{suffix}.json").read_text())["items"]
    items = [x for x in items if all((EDITED / d / f"{x['coco_test_index']}.jpg").exists() for d in ["source", *GENERATORS])]
    images = {d: [Image.open(EDITED / d / f"{x['coco_test_index']}.jpg").convert("RGB") for x in items] for d in ["source", *GENERATORS]}
    return images, items


def generated_scores(image: torch.Tensor, prompt: torch.Tensor) -> dict:
    similarity = image @ prompt.T  # (images, prompts); image i was made from prompt i
    own = similarity.diagonal()
    n, out = len(image), {}
    for name, beaten_by in (("photo -> prompt", (similarity >= own[:, None]).sum(1) - 1), ("prompt -> photo", (similarity >= own[None]).sum(0) - 1)):
        hit = beaten_by.cpu() == 0
        out[f"{name} R@1"] = round(100 * hit.float().mean().item(), 2)
        out[f"{name} R@1 95% CI"] = percent_ci(hit)
        if n > 250:  # chance that no competitor is drawn when 249 of the other n - 1 join the own one
            p = torch.from_numpy(hypergeom.cdf(0, n - 1, beaten_by.cpu().numpy(), 249))
            out[f"{name} R@1 among 250"] = round(100 * p.mean().item(), 2)
            out[f"{name} R@1 among 250 95% CI"] = percent_ci(p)
    wins = (own > (image * prompt.roll(1, 0)).sum(1)).cpu()
    return out | {"mean cosine with its prompt": round(own.mean().item(), 4), "beats a wrong prompt": round(100 * wins.float().mean().item(), 2)}


def edit_scores(source, edited, old, new, is_object) -> dict:
    happened = ((edited * new).sum(1) > (edited * old).sum(1)).float()
    control = ((source * new).sum(1) > (source * old).sum(1)).float()
    return {kind: {"edit happened": round(100 * happened[keep].mean().item(), 2), "edit happened 95% CI": percent_ci(happened[keep] > 0),
                   "control (unedited photo)": round(100 * control[keep].mean().item(), 2), "control 95% CI": percent_ci(control[keep] > 0)}
            for kind, keep in (("object", is_object), ("colour", ~is_object))}


@torch.no_grad()
def main(scale: int):
    suffix = "" if scale == 250 else f"_{scale}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"raw{suffix}").mkdir(exist_ok=True)
    gen_images, prompts, gen_items = load_generated(suffix)
    edit_images, edits = load_edits(suffix)
    is_object = torch.tensor([x["kind"] == "object" for x in edits])
    old, new = [x["old_caption"] for x in edits], [x["new_caption"] for x in edits]
    m = torch.load(ROOT / OURS_CHECKPOINT, map_location="cpu", weights_only=False)["metrics"]
    val = (m["i2t_R@1"] + m["t2i_R@1"]) / 2
    generated = {"prompts": len(prompts), "our best run": OURS_CHECKPOINT, "its CC3M validation R@1": round(100 * val, 2), "judges": {}}
    edited = {"edits": len(edits), "object": int(is_object.sum()), "colour": int((~is_object).sum()), "judges": {}}

    for name in JUDGES:  # one judge on the GPU at a time
        judge = load_judge(name, ROOT / "out")
        prompt = judge.embed_texts(prompts)
        gen_embedded = {s: judge.embed_images(images) for s, images in gen_images.items()}
        generated["judges"][name] = {s: generated_scores(v, prompt) for s, v in gen_embedded.items()}
        image = {d: judge.embed_images(images).cpu() for d, images in edit_images.items()}
        text = judge.embed_texts(old + new).cpu()
        edited["judges"][name] = {g: edit_scores(image["source"], image[g], text[:len(old)], text[len(old):], is_object) for g in GENERATORS}
        torch.save({"generation items": gen_items, "prompts": prompt.half().cpu(), "generated images": {s: v.half().cpu() for s, v in gen_embedded.items()},
                    "edit items": edits, "old captions": text[:len(old)].half(), "new captions": text[len(old):].half(),
                    "edit images": {d: v.half() for d, v in image.items()}}, OUT / f"raw{suffix}" / f"{name.replace(' ', '_')}.pt")
        print(name, json.dumps(generated["judges"][name]), flush=True)
        del judge
        torch.cuda.empty_cache()

    encoder = ImageEncoder()  # how much of the photo each editor kept
    source = encoder(edit_images["source"])
    edited["kept the rest (DINOv2-B similarity)"] = {}
    for g in GENERATORS:
        kept = F.cosine_similarity(source, encoder(edit_images[g]), dim=1)
        edited["kept the rest (DINOv2-B similarity)"][g] = {"object": round(kept[is_object].mean().item(), 3), "colour": round(kept[~is_object].mean().item(), 3)}

    (OUT / f"generated{suffix}.json").write_text(json.dumps(generated, indent=1))
    (OUT / f"edits{suffix}.json").write_text(json.dumps(edited, indent=1))
    draw_generated(generated, FIGURES / f"generated{suffix}.png")
    draw_edits(edited, FIGURES / f"edits{suffix}.png")
    print(json.dumps(edited, indent=1))


INK, SOFT, GRID = "#12141d", "#565b6e", "#dfe2ec"
COLOURS = {"real COCO photo": "#8b8f9e", "flux": "#2347e0", "qwen": "#0b7285"}
plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "savefig.facecolor": "white", "savefig.dpi": 160})


def style(ax):
    ax.grid(axis="x", color=GRID, lw=1), ax.set_axisbelow(True), ax.tick_params(length=0, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)


def draw_generated(results: dict, path: Path):
    """Per judge: R@1 (photo -> prompt) for real photos and both generators"""
    judges = [j for j in JUDGES if j != "no layer"]
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    y = np.arange(len(judges))[::-1] * 1.2
    # with more than 250 prompts, show the average over collections of 250, comparable with the 250 sample
    key = "photo -> prompt R@1 among 250" if results["prompts"] > 250 else "photo -> prompt R@1"
    for k, (source, label) in enumerate([("real COCO photo", "Real COCO photo"), ("flux", "FLUX.2 klein 4B"), ("qwen", "Qwen-Image 2.1 Turbo")]):
        values = [results["judges"][j][source][key] for j in judges]
        ci = [results["judges"][j][source].get(key + " 95% CI", [v, v]) for j, v in zip(judges, values)]
        bars = ax.barh(y + (1 - k) * .32, values, height=.3, color=COLOURS[source], label=label,
                       xerr=[[v - lo for v, (lo, _) in zip(values, ci)], [hi - v for v, (_, hi) in zip(values, ci)]],
                       error_kw=dict(ecolor=INK, elinewidth=1.2, capsize=3))
        for b, v, (_, hi) in zip(bars, values, ci):
            ax.text(hi + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=11, weight="bold")
    ax.set_yticks(y, [LABELS[j] for j in judges]), ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    among = 250 if results["prompts"] > 250 else results["prompts"]
    ax.set_xlabel(f"R@1: the image finds its own prompt among {among} (chance {100 / among:.1f}%)"
                  + (f"; averaged over collections from {results['prompts']:,} prompts; 95% intervals" if results["prompts"] > 250 else ""))
    fig.suptitle("Generated images match their prompt better than real photos match their caption", x=0.01, ha="left", weight="bold", fontsize=14)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=11, borderaxespad=0.3)
    style(ax)
    fig.savefig(path), plt.close(fig)


def draw_edits(results: dict, path: Path):
    """Per judge and edit type: edited photo vs unedited photo, closer to the new caption?"""
    judges = JUDGES
    cases = [("flux", "object"), ("flux", "colour"), ("qwen", "object"), ("qwen", "colour")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)  # room between panels, so "100%" and the next "0%" do not touch
    y = np.arange(len(judges))[::-1]
    for ax, (g, kind) in zip(axes, cases):
        d = [results["judges"][j][g][kind] for j in judges]
        for offset, key, colour, label in ((.19, "edit happened", "#2347e0", "edited photo"),
                                           (-.19, "control (unedited photo)", "#8b8f9e", "unedited photo (control)")):
            values = [r[key] for r in d]
            bars = ax.barh(y + offset, values, height=.36, color=colour, label=label)
            for b, v in zip(bars, values):
                ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=10.5)
        ax.axvline(50, color=SOFT, ls="--", lw=1.2)
        ax.set_xlim(0, 105), ax.set_xticks([0, 50, 100], ["0", "50", "100"])
        ax.set_title(f"{'FLUX' if g == 'flux' else 'Qwen'}, {kind} swap ({results[kind]})", loc="left", weight="bold", fontsize=13)
        style(ax)
    axes[0].set_yticks(y, [LABELS[j] for j in judges])
    fig.supxlabel("% of edits", color=SOFT, fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower left", ncol=2, fontsize=11)
    fig.suptitle("Is the photo closer to the new caption than to the old one?", x=0.01, ha="left", weight="bold", fontsize=15)
    fig.savefig(path), plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scale", type=int, choices=[250, 1000], default=250)
    parser.add_argument("--figures", action="store_true", help="redraw the figures from the saved results, no judging")
    args = parser.parse_args()
    if args.figures:
        suffix = "" if args.scale == 250 else f"_{args.scale}"
        draw_generated(json.loads((OUT / f"generated{suffix}.json").read_text()), FIGURES / f"generated{suffix}.png")
        draw_edits(json.loads((OUT / f"edits{suffix}.json").read_text()), FIGURES / f"edits{suffix}.png")
    else:
        main(args.scale)
