"""Result 2: how robust is SAIL's aligned pair to changed captions and photos?

Usage:
    python scripts/sail_robustness.py rewrite   # Qwen2.5-1.5B rewrites every first caption -> results/sail/rewrites.json
    python scripts/sail_robustness.py encode    # changed photos and captions through DINOv2-L / GTE -> results/sail/changed.pt
    python scripts/sail_robustness.py score     # -> results/sail/robustness.json, figures/robustness.png
(no stage: all three in order; scripts/sail_coco.py must have run first, for the unchanged features)

One caption per photo (its first), COCO Karpathy test. One change at a time (align/data/changes.py):
    captions  another person's caption (COCO's 2nd), a language-model rewrite, typos, words shuffled, one colour or
              one object swapped. Each changed caption searches the 5,000 unchanged photos.
    photos    heavy JPEG, greyscale, blur, centre crop, main object hidden. Each changed photo searches the 5,000
              unchanged first captions.
Two numbers per change:
    R@1 changed against unchanged, on the same photos (swaps apply only to captions with a word from the table)
    head to head: how often the original is closer than the changed version (caption rows: to the photo; photo rows:
                  to the caption). 50 = cannot tell them apart.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data import changes  # noqa: E402
from align.data.coco import PhotoReader, annotations, karpathy_split  # noqa: E402
from align.encoders import GTEEncoder, ImageEncoder  # noqa: E402
from align.evaluation.bootstrap import bootstrap_ci, percent_ci  # noqa: E402
from align.model.sail import load_sail  # noqa: E402

OUT, FIGURE = ROOT / "results/sail", ROOT / "figures/robustness.png"
REWRITER = "Qwen/Qwen2.5-1.5B-Instruct"
REWRITE_ASK = ("Rewrite this image caption in different words. Keep every fact: the same objects, counts, colours, "
               "actions and positions. Add nothing. Reply with one sentence only.\nCaption: ")
PHOTO_CHANGES = {"heavy JPEG": changes.heavy_jpeg, "greyscale": changes.greyscale, "blur": changes.blur,
                 "centre crop 60%": changes.centre_crop}


@torch.no_grad()
def rewrite():
    """Greedy decoding, so the same model gives the same rewrites"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    captions = karpathy_split("test").captions[::5]
    tokenizer = AutoTokenizer.from_pretrained(REWRITER, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(REWRITER, dtype=torch.bfloat16).cuda().eval()
    by_length, rewrites = sorted(range(len(captions)), key=lambda i: len(captions[i])), {}
    for start in range(0, len(by_length), 128):
        rows = by_length[start:start + 128]
        chats = [tokenizer.apply_chat_template([{"role": "user", "content": REWRITE_ASK + captions[i]}], tokenize=False,
                                               add_generation_prompt=True) for i in rows]
        tokens = tokenizer(chats, return_tensors="pt", padding=True).to("cuda")
        new = model.generate(**tokens, max_new_tokens=48, do_sample=False)[:, tokens.input_ids.shape[1]:]
        for i, text in zip(rows, tokenizer.batch_decode(new, skip_special_tokens=True)):
            rewrites[i] = text.strip().split("\n")[0]
    (OUT / "rewrites.json").write_text(json.dumps([[captions[i], rewrites[i]] for i in range(len(captions))], indent=0))


def changed_captions() -> dict[str, list[str | None]]:
    """Every caption change, one per photo; None where a swap finds no word from its table"""
    captions = karpathy_split("test").captions
    first, rng = captions[::5], random.Random(0)  # one generator, used in this order: typos, then shuffles
    rewrites = json.loads((OUT / "rewrites.json").read_text())
    assert [original for original, _ in rewrites] == first
    return {"another person's caption": captions[1::5],
            "rewritten by a language model": [new for _, new in rewrites],
            "typos": [changes.typos(c, rng) for c in first],
            "word order shuffled": [changes.shuffle_words(c, rng) for c in first],
            "one colour swapped": [changes.swap_one_word(c, changes.COLOUR_SWAPS) for c in first],
            "one object swapped": [changes.swap_one_word(c, changes.OBJECT_SWAPS) for c in first]}


def encode():
    test = karpathy_split("test")
    boxes = changes.main_object_boxes(test.ids, annotations())
    photos, read = {name: [] for name in [*PHOTO_CHANGES, "main object hidden"]}, PhotoReader()
    encoder = ImageEncoder(name="facebook/dinov2-large")
    for start in range(0, len(test.files), 256):  # a batch of photos at a time: all 5,000 decoded would not fit
        batch = [read(f) for f in test.files[start:start + 256]]
        for name, change in PHOTO_CHANGES.items():
            photos[name].append(encoder([change(p) for p in batch], batch_size=64))
        # photos without a non-person object stay unchanged here and are left out when scoring
        photos["main object hidden"].append(encoder([changes.hide_box(p, b) if b else p
                                                     for p, b in zip(batch, boxes[start:start + 256])], batch_size=64))
    del encoder
    out = {"photos": {name: torch.cat(v) for name, v in photos.items()},
           "has main object": torch.tensor([b is not None for b in boxes])}
    text_encoder, out["captions"] = GTEEncoder(), {}
    for name, captions in changed_captions().items():
        out["captions"][name] = (text_encoder([c or "" for c in captions]), torch.tensor([c is not None for c in captions]))
    torch.save(out, OUT / "changed.pt")


def hits_at_1(query: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    """query[i]'s partner is gallery[i] -> (N,) True where it is found first; ties count as misses"""
    similarity = query @ gallery.T
    return ((similarity >= similarity.diagonal()[:, None]).sum(dim=1) - 1) == 0


def compare(new_hits, old_hits, original_wins, keep) -> dict:
    """R@1 changed and unchanged on the same photos, with 95% intervals: the change in R@1 is a paired difference"""
    new_hits, old_hits, original_wins = new_hits[keep].cpu(), old_hits[keep].cpu(), original_wins[keep].cpu()
    pct = lambda x: round(100 * x.float().mean().item(), 2)
    return {"photos": int(keep.sum()), "R@1 changed": pct(new_hits), "R@1 unchanged": pct(old_hits),
            "change in R@1 95% CI": [round(100 * x, 2) for x in bootstrap_ci(new_hits.float() - old_hits.float())],
            "original wins head to head": pct(original_wins), "original wins head to head 95% CI": percent_ci(original_wins)}


@torch.no_grad()
def score():
    sail = load_sail().cuda()
    image, text = (x.cuda() for x in torch.load(OUT / "features_test.pt", weights_only=True))
    photos, captions = sail.encode_image(image), sail.encode_text(text[::5])  # unchanged, first caption only
    changed = torch.load(OUT / "changed.pt", weights_only=True)
    has_object = changed["has main object"].cuda()
    results = {"captions (caption -> photo)": {}, "photos (photo -> caption)": {}}
    for name, (features, keep) in changed["captions"].items():
        keep, new = keep.cuda(), sail.encode_text(features.cuda())
        results["captions (caption -> photo)"][name] = compare(hits_at_1(new, photos), hits_at_1(captions, photos),
                                                               (photos * captions).sum(1) > (photos * new).sum(1), keep)
    for name, features in changed["photos"].items():
        keep = has_object if name == "main object hidden" else torch.ones_like(has_object)
        new = sail.encode_image(features.cuda())
        results["photos (photo -> caption)"][name] = compare(hits_at_1(new, captions), hits_at_1(photos, captions),
                                                             (captions * photos).sum(1) > (captions * new).sum(1), keep)
    (OUT / "robustness.json").write_text(json.dumps(results, indent=1))
    draw(results, FIGURE)
    print(json.dumps(results, indent=1), f"\n-> {FIGURE}")


def draw(results: dict, path: Path):
    """Left: R@1, unchanged against changed. Right: how often the original wins the head to head."""
    INK, SOFT, GRID, AFTER, BEFORE = "#12141d", "#565b6e", "#dfe2ec", "#2347e0", "#8b8f9e"
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 13, "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                         "savefig.facecolor": "white", "savefig.dpi": 160})
    cap, pho = "captions (caption -> photo)", "photos (photo -> caption)"
    groups = [("Caption, same meaning", cap, "ideal: 50%, no preference",
               [("another person's caption", "Written by another person"), ("rewritten by a language model", "Rewritten by a language model"),
                ("typos", "Typos in a quarter of the words")]),
              ("Caption, meaning broken", cap, "ideal: 100%, the original wins",
               [("word order shuffled", "Word order shuffled"), ("one colour swapped", "One colour swapped"), ("one object swapped", "One object swapped")]),
              ("Photo, same content", pho, "ideal: 50%, no preference",
               [("heavy JPEG", "Heavy JPEG compression"), ("greyscale", "Greyscale"), ("blur", "Blur"), ("centre crop 60%", "Cropped to the centre 60%")]),
              ("Photo, content removed", pho, "ideal: 100%, the original wins", [("main object hidden", "Main object hidden")])]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 8.2), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    y, ticks, heads = 0, [], []
    for title, side, ideal, rows in groups:
        heads.append((y, title, ideal))
        y += 1
        for key, label in rows:
            r = results[side][key]
            a, b, wins = r["R@1 unchanged"], r["R@1 changed"], r["original wins head to head"]
            ax.plot([a, b], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=2)
            ax.scatter(a, y, s=95, color=BEFORE, edgecolors="white", lw=1.5, zorder=3)
            ax.scatter(b, y, s=95, color=AFTER, edgecolors="white", lw=1.5, zorder=4)
            ax.text(b + (1.3 if b >= a else -1.3), y, f"{b:.1f}%", ha="left" if b >= a else "right", va="center", weight="bold", fontsize=12)
            bx.barh(y, wins, height=.56, color=AFTER, zorder=3)
            bx.text(wins + 1.2, y, f"{wins:.1f}%", va="center", weight="bold", fontsize=12, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
            ticks.append((y, label + (f" ({r['photos']:,} photos)" if r["photos"] != 5000 else "")))
            y += 1
        y += .45
    for h, title, ideal in heads:
        ax.text(-.012, h, title, weight="bold", ha="right", va="center", transform=ax.get_yaxis_transform())
        bx.text(0, h, ideal, color=SOFT, va="center", fontsize=11.5, style="italic")
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]), ax.set_ylim(y - .6, -.6)
    ax.set_xlim(0, 55), ax.set_xticks(range(0, 51, 10), [f"{v}%" for v in range(0, 51, 10)])
    ax.set_xlabel("R@1 after alignment, among 5,000 photos (one caption each)")
    ax.set_title("Search: does it still find the right match?", loc="left", weight="bold", fontsize=14)
    bx.set_xlim(0, 108), bx.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    bx.axvline(50, color=SOFT, ls="--", lw=1.2, zorder=4)
    bx.set_xlabel("% of pairs where the original is closer\n(caption rows: to the photo; photo rows: to the caption)")
    bx.set_title("Head to head: original or changed?", loc="left", weight="bold", fontsize=14)
    for a in (ax, bx):
        a.grid(axis="x", color=GRID, lw=1), a.set_axisbelow(True), a.tick_params(length=0, pad=8)
        for side in a.spines.values():
            side.set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, c=c, label=l) for c, l in ((BEFORE, "unchanged"), (AFTER, "changed"))],
              loc="lower left", frameon=False, handletextpad=.2)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path), plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", choices=["rewrite", "encode", "score"], help="default: all three in order")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in args.stages or ["rewrite", "encode", "score"]:
        globals()[stage]()


if __name__ == "__main__":
    main()
