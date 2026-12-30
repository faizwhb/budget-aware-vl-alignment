"""Negation: does an aligned model understand "no"? Our model, SAIL, SigLIP and CLIP on the COCO Karpathy test photos.

Usage:
    python scripts/negation.py build            # -> results/negation/tests.json
    python scripts/negation.py encode <judge>   # -> results/negation/emb/<judge>.pt   (judge: ours | sail | siglip | clip)
    python scripts/negation.py lm               # -> results/negation/lm.pt             (the text-only check)
    python scripts/negation.py score            # -> results/negation/scores.json, figures/negation.png, figures/negation_search.png
    add --limit N to encode, lm and score to try the first N of the 5,000 photos only (e.g. on the CPU with --device cpu)

Per photo, two COCO objects: the one that covers most of the photo (present) and a random one that is neither labelled
in the photo nor named in any of its 5 captions (absent). Each test is one question with two captions, a true and a
false one: is the photo closer to the true caption? Chance is 50%.

    1  control, no negation       "a photo of a <present>."                 vs "a photo of a <absent>."
    2  present object: yes or no  "a photo of a <present>."                 vs "a photo with no <present>."
    3  absent object: no or yes   "a photo with no <absent>."               vs "a photo of a <absent>."
    4  which object is denied, said four ways (true denies the absent one, false the present one):
                                  "a photo with no <x>."  "a photo without a <x>."  "there is no <x> in this photo."
                                  "this is not a photo of a <x>."
    5  same words, swapped        "a photo of a <present> and no <absent>." vs "a photo of an <absent> and no <present>."
                                  "a photo with no <absent> and a <present>." vs "a photo with no <present> and an <absent>."
    6  after a real caption       "<caption> There is no <absent>."         vs "<caption> There is no <present>."
    7  a contradiction added      "<caption>"                               vs "<caption> There is no <present>."

Test 5 has the same words on both sides: a model that reads only which words are there cannot pass it. It comes in
both orders, so that a model that only favours the object named first passes one and fails the other. Test 6 is
Result 6's negation test (scripts/failures.py), with the objects chosen as above. A text-only language model
(no photo) takes the same tests; where it passes, the wording gives the answer away.

Also, search: for each COCO object in at least 50 of the photos, rank all 5,000 photos by "a photo of a <x>." and by "a photo with no <x>."; how many
of the 50 best contain the object? And the text side: cosine between "a photo of a <x>." and "a photo with no <x>.",
against the cosine between "a photo of a <x>." and "a photo of a <another object>.", in each text space.
Confidence intervals: bootstrap over photos (2,000 resamples, seed 0). The random choices use seed 0.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.changes import a_or_an, plural, sentence  # noqa: E402
from align.data.coco import PhotoReader, karpathy_split, object_labels  # noqa: E402
from align.evaluation.bootstrap import percent_ci  # noqa: E402
from align.judges import load_judge, text_only_scores  # noqa: E402

OUT, FIGURES = ROOT / "results/negation", ROOT / "figures"
SEED, TOP = 0, 50
JUDGES = {"ours": "Ours (DINOv2-B + EmbeddingGemma + MLP)", "sail": "SAIL (DINOv2-L + GTE-large + its layer)",
          "siglip": "SigLIP B/16", "clip": "CLIP ViT-B/32"}
DENY = {"with no": lambda x: f"a photo with no {x}.", "without": lambda x: f"a photo without {a_or_an(x)}.",
        "there is no": lambda x: f"there is no {x} in this photo.", "not a photo of": lambda x: f"this is not a photo of {a_or_an(x)}."}
AFFIRM = lambda x: f"a photo of {a_or_an(x)}."
TESTS = {  # name: (true caption, false caption), from (present, absent, caption)
    "control: which object is there (no negation)": lambda p, a, c: (AFFIRM(p), AFFIRM(a)),
    "present object: affirmed vs denied": lambda p, a, c: (AFFIRM(p), DENY["with no"](p)),
    "absent object: denied vs affirmed": lambda p, a, c: (DENY["with no"](a), AFFIRM(a)),
    **{f"which object is denied: '{k}'": (lambda f: lambda p, a, c: (f(a), f(p)))(f) for k, f in DENY.items()},
    "same words, swapped: present object first": lambda p, a, c: (f"a photo of {a_or_an(p)} and no {a}.", f"a photo of {a_or_an(a)} and no {p}."),
    "same words, swapped: present object last": lambda p, a, c: (f"a photo with no {a} and {a_or_an(p)}.", f"a photo with no {p} and {a_or_an(a)}."),
    "after a caption: which object is denied": lambda p, a, c: (f"{c} There is no {a}.", f"{c} There is no {p}."),
    "after a caption: contradiction added": lambda p, a, c: (c, f"{c} There is no {p}."),
}


def named_in(name, captions):
    """Does any caption name the object ('dog' or 'dogs'; for 'sports ball', its last word 'ball' too)?"""
    words = {name, plural(name), name.split()[-1], plural(name.split()[-1])}
    text = " ".join(captions).lower()
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def build():
    rng = random.Random(SEED)
    test = karpathy_split("test")
    caps = [test.captions[5 * i:5 * i + 5] for i in range(5000)]
    share, _, _, names = object_labels(test.ids)
    photos = []
    for r in range(5000):
        if not share[r]:
            continue
        present = max(share[r], key=share[r].get)
        absent = rng.choice([n for n in names if n not in share[r] and not named_in(n, caps[r])])
        photos.append({"row": r, "present": present, "share": round(share[r][present], 4), "absent": absent,
                       "caption": sentence(caps[r][0])})
    contains = {n: [r for r in range(5000) if n in share[r]] for n in names}
    tests = {"seed": SEED, "photos": photos, "names": names, "contains": contains}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tests.json").write_text(json.dumps(tests))
    x = photos[0]
    print(f"{len(photos)} photos with at least one COCO object; e.g. row {x['row']}: present {x['present']!r}, absent {x['absent']!r}")
    for name, make in TESTS.items():
        print(f"  {name:48s} {make(x['present'], x['absent'], x['caption'])}")


def pairs(tests, limit=None):
    """{test: (rows, true captions, false captions)}"""
    photos = [x for x in tests["photos"] if limit is None or x["row"] < limit]
    out = {}
    for name, make in TESTS.items():
        made = [make(x["present"], x["absent"], x["caption"]) for x in photos]
        out[name] = ([x["row"] for x in photos], [m[0] for m in made], [m[1] for m in made])
    return out


def search_texts(tests):
    return {"affirmed": [AFFIRM(n) for n in tests["names"]], "denied": [DENY["with no"](n) for n in tests["names"]]}


def all_texts(tests, limit=None):
    texts = set()
    for _, a, b in pairs(tests, limit).values():
        texts |= set(a) | set(b)
    for v in search_texts(tests).values():
        texts |= set(v)
    return sorted(texts)


@torch.no_grad()
def encode(name, device="cuda", limit=None):
    tests = json.loads((OUT / "tests.json").read_text())
    judge, texts, files = load_judge(name, ROOT / "out", device), all_texts(tests, limit), karpathy_split("test").files[:limit]
    read = PhotoReader()
    out = {"texts": texts, "max_tokens": judge.max_tokens, "limit": limit}
    out["text"] = torch.cat([judge.embed_texts(texts[i:i + 4096]).cpu() for i in range(0, len(texts), 4096)])
    if judge.raw_texts(texts[:1]) is not None:
        out["text_raw"] = torch.cat([judge.raw_texts(texts[i:i + 4096]).cpu() for i in range(0, len(texts), 4096)])
    out["images"] = torch.cat([judge.embed_images([read(f) for f in files[i:i + 256]]).cpu() for i in range(0, len(files), 256)])
    if name == "ours":
        out["checkpoint"] = str(judge.checkpoint.relative_to(ROOT))
    (OUT / "emb").mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT / "emb" / f"{name}.pt")
    print(f"{name}: {len(texts)} texts, {len(files)} photos -> {OUT / 'emb' / f'{name}.pt'}")


def lm(device="cuda", limit=None):
    """The text-only check, as in scripts/failures.py"""
    texts = all_texts(json.loads((OUT / "tests.json").read_text()), limit)
    torch.save({"texts": texts, "mean log-prob per token": text_only_scores(texts, device)}, OUT / "lm.pt")


unit = lambda x: F.normalize(x.float(), dim=-1)


class Saved:
    """One judge's saved embeddings, looked up by text"""

    def __init__(self, path):
        self.saved = torch.load(path, weights_only=False)
        self.row = {t: i for i, t in enumerate(self.saved["texts"])}

    def texts(self, strings, kind="text"):
        """kind: text (the judge's output) | text_raw (its text tower alone)"""
        return unit(self.saved[kind][[self.row[s] for s in strings]])


def score_tests(tests, judges, lm_scores, limit):
    out = {}
    for name, (rows, true, false) in pairs(tests, limit).items():
        result = out[name] = {"example": list(TESTS[name]("dog", "giraffe", "<caption>"))}
        for j, judge in judges.items():
            photos = unit(judge.saved["images"][rows])
            hits = (photos * judge.texts(true)).sum(1) > (photos * judge.texts(false)).sum(1)  # a tie counts as a miss
            result[j] = {"photo prefers the true caption": round(100 * hits.float().mean().item(), 2), "95% CI": percent_ci(hits)}
        if lm_scores is not None:
            hits = lm_scores(true) > lm_scores(false)
            result["text-only language model"] = {"prefers the true caption": round(100 * hits.float().mean().item(), 2),
                                                  "95% CI": percent_ci(hits)}
    return out


def score_search(tests, judges):
    """Of the 50 photos closest to "a photo of a <x>." or to "a photo with no <x>.", how many contain <x>?"""
    n_photos = min(len(judge.saved["images"]) for judge in judges.values()) if judges else 0
    top = max(1, min(TOP, n_photos // 100))  # 50 of the 5,000 photos; fewer in a --limit trial
    names = [n for n in tests["names"] if sum(r < n_photos for r in tests["contains"][n]) >= top]  # so that 100% is possible
    contains = torch.zeros(len(names), n_photos, dtype=torch.bool)
    for k, n in enumerate(names):
        contains[k, [r for r in tests["contains"][n] if r < n_photos]] = True
    queries = {kind: [texts[tests["names"].index(n)] for n in names] for kind, texts in search_texts(tests).items()}
    out = {"top": top, "objects": len(names), "base rate %": round(100 * contains.float().mean().item(), 2)}
    for j, judge in judges.items():
        photos = unit(judge.saved["images"][:n_photos])
        out[j] = {}
        for kind, texts in queries.items():
            best = (judge.texts(texts) @ photos.T).topk(top, dim=1).indices
            share = contains.gather(1, best).float().mean(1)  # per object
            out[j][kind] = {"% of the top photos that contain the object": round(100 * share.mean().item(), 2),
                            "per object": dict(zip(names, [round(100 * v, 1) for v in share.tolist()]))}
    return out


def score_text_side(tests, judges):
    """Is "a photo with no <x>." closer to "a photo of a <x>." than "a photo of a <another object>." is?"""
    affirmed, denied = search_texts(tests)["affirmed"], search_texts(tests)["denied"]
    others = ~torch.eye(len(affirmed), dtype=torch.bool)
    out = {}
    for j, judge in judges.items():
        out[j] = {}
        for kind in ("text_raw", "text"):
            if kind not in judge.saved:
                continue
            A, D = judge.texts(affirmed, kind), judge.texts(denied, kind)
            same_object = (A * D).sum(1)
            out[j]["text tower alone" if kind == "text_raw" else "after alignment"] = {
                "cos(a photo of a <x>, a photo with no <x>)": round(same_object.mean().item(), 3),
                "cos(a photo of a <x>, a photo of a <y>)": round((A @ A.T)[others].mean().item(), 3),
                "cos(a photo with no <x>, a photo of a <x>) > every cos(a photo with no <x>, a photo of a <y>), % of objects":
                    round(100 * (same_object[:, None] > (D @ A.T).masked_fill(~others, -2)).all(1).float().mean().item(), 2)}
    return out


def score(limit=None):
    tests = json.loads((OUT / "tests.json").read_text())
    judges = {j: Saved(OUT / "emb" / f"{j}.pt") for j in JUDGES if (OUT / "emb" / f"{j}.pt").exists()}
    lm_scores = None
    if (OUT / "lm.pt").exists():
        saved = torch.load(OUT / "lm.pt", weights_only=False)
        row = {t: i for i, t in enumerate(saved["texts"])}
        lm_scores = lambda strings: saved["mean log-prob per token"][[row[s] for s in strings]]

    results = {"judges": {j: JUDGES[j] for j in judges},
               "checkpoint": judges["ours"].saved.get("checkpoint") if "ours" in judges else None,
               "photos": len(pairs(tests, limit)[next(iter(TESTS))][0]),
               "tests": score_tests(tests, judges, lm_scores, limit),
               "search": score_search(tests, judges),
               "text side": score_text_side(tests, judges)}

    suffix = f"_limit{limit}" if limit else ""
    (OUT / f"scores{suffix}.json").write_text(json.dumps(results, indent=1))
    draw(results, FIGURES / f"negation{suffix}.png", FIGURES / f"negation_search{suffix}.png")
    for name, r in results["tests"].items():
        cells = "  ".join(f"{j} {r[j]['photo prefers the true caption']:6.2f}" for j in judges)
        text_only = f"  text-only {r['text-only language model']['prefers the true caption']:6.2f}" if lm_scores else ""
        print(f"{name:52s} {cells}{text_only}")
    print(json.dumps({k: v for k, v in results["search"].items() if k not in judges} |
                     {j: {k: v["% of the top photos that contain the object"] for k, v in results["search"][j].items()} for j in judges}))
    print(json.dumps(results["text side"], indent=1))


def draw(res, path, search_path):
    import matplotlib.pyplot as plt
    INK, SOFT, GRID = "#12141d", "#565b6e", "#dfe2ec"
    COLOURS = {"ours": "#257de0", "sail": "#f47230", "siglip": "#00b894", "clip": "#f2a600"}  # categorical slots 1-4, fixed per judge
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 13, "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                         "savefig.facecolor": "white", "savefig.dpi": 160})
    judges = [j for j in COLOURS if j in res["judges"]]
    tests = list(res["tests"])
    fig, ax = plt.subplots(figsize=(15, 1.6 + 0.95 * len(tests)), layout="constrained")
    h = 0.8 / max(len(judges), 1)
    for k, name in enumerate(tests):
        for i, j in enumerate(judges):
            r = res["tests"][name][j]
            v, (lo, hi) = r["photo prefers the true caption"], r["95% CI"]
            y = k + (i - (len(judges) - 1) / 2) * h
            ax.barh(y, v, height=h - 0.04, color=COLOURS[j], zorder=3)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=4)
            ax.text(hi + 0.8, y, f"{v:.1f}", va="center", fontsize=10, color=INK, zorder=5)
        lm_r = res["tests"][name].get("text-only language model")
        if lm_r:
            ax.text(103, k, f"{lm_r['prefers the true caption']:.1f}", va="center", ha="left", fontsize=10.5, color=SOFT)
    if any("text-only language model" in r for r in res["tests"].values()):
        ax.text(103, -0.55, "text only,\nno photo", va="bottom", ha="left", fontsize=10, color=SOFT, style="italic")
    ax.axvline(50, color=SOFT, ls="--", lw=1.2, zorder=4)
    ax.set_yticks(range(len(tests)), [f"{t}\n“{res['tests'][t]['example'][0]}”  vs  “{res['tests'][t]['example'][1]}”"
                                      for t in tests], fontsize=10.5)
    ax.set_ylim(len(tests) - 0.5, -0.5), ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_xlabel(f"% of {res['photos']:,} COCO photos closer to the true caption (chance: 50%; bars: 95% CI)")
    ax.set_title("Does the aligned model understand “no”?  (examples: a photo with a dog and no giraffe)", loc="left",
                 weight="bold", fontsize=14, pad=34)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOURS[j]) for j in judges], labels=[res["judges"][j] for j in judges],
              loc="upper center", bbox_to_anchor=(0.5, -0.06 - 0.3 / len(tests)), ncol=2, frameon=False)
    ax.grid(axis="x", color=GRID, lw=1), ax.set_axisbelow(True), ax.tick_params(length=0, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path), plt.close(fig)

    s = res["search"]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    w = 0.8 / max(len(judges), 1)
    for i, j in enumerate(judges):
        for k, kind in enumerate(("affirmed", "denied")):
            v = s[j][kind]["% of the top photos that contain the object"]
            x = k + (i - (len(judges) - 1) / 2) * w
            ax.bar(x, v, width=w - 0.04, color=COLOURS[j], zorder=3, label=res["judges"][j] if k == 0 else None)
            ax.text(x, v + 1.5, f"{v:.1f}", ha="center", fontsize=10.5, color=INK)
    ax.axhline(s["base rate %"], color=SOFT, ls="--", lw=1.2, zorder=4)
    ax.text(1.45, s["base rate %"] + 1.5, f"all photos: {s['base rate %']:.1f}%", ha="right", fontsize=10.5, color=SOFT)
    ax.set_xticks([0, 1], ["“a photo of a <x>.”\n(ideal: 100%)", "“a photo with no <x>.”\n(ideal: 0%)"])
    ax.set_ylim(0, 105), ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_ylabel(f"of the {s['top']} best photos, % with <x>")
    ax.set_title(f"Search for <x>, and for “no <x>”: mean over {s['objects']} COCO objects", loc="left", weight="bold", fontsize=14)
    ax.legend(frameon=False, loc="upper right", fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=1), ax.set_axisbelow(True), ax.tick_params(length=0, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(search_path), plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=["build", "encode", "lm", "score"])
    p.add_argument("judge", nargs="?", choices=list(JUDGES))
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None, help="only the first N photos (a quick try)")
    a = p.parse_args()
    if a.action == "build":
        build()
    elif a.action == "encode":
        if a.judge is None:
            p.error("encode needs a judge")
        encode(a.judge, a.device, a.limit)
    elif a.action == "lm":
        lm(a.device, a.limit)
    else:
        score(a.limit)


if __name__ == "__main__":
    main()
