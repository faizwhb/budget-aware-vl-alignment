"""Result 6, checked against a published benchmark: SugarCrepe (Hsieh et al., NeurIPS 2023 Datasets and Benchmarks).

Usage:
    python scripts/sugarcrepe.py encode <judge>   # -> results/sugarcrepe/emb/<judge>.pt  (ours | no layer | sail | siglip | clip)
    python scripts/sugarcrepe.py lm               # -> results/sugarcrepe/lm.pt            (the text-only check)
    python scripts/sugarcrepe.py score            # -> results/sugarcrepe/scores.json

Data: the seven test files of github.com/RAIVNLab/sugar-crepe (data/*.json) in data/sugarcrepe/. Each item is a COCO
val2017 photo, its true caption and a changed one; all 1,560 photos are also COCO val2014 photos, read from
data/coco/val2014.zip by their COCO id. The changes were written by a language model and filtered so that the changed
caption reads as naturally as the true one (the point of SugarCrepe: a model that sees only the text should not pass).

    replace  one object, attribute or relation replaced        "a tan toilet" -> "a white toilet"
    swap     two objects or two attributes trade places         "blue bathroom, white towels" -> "white bathroom, blue towels"
    add      an object or attribute added that isn't there      "a cat and dog" -> "... under a blanket"

The measure is SugarCrepe's own: % of items where the photo is closer to the true caption than to the changed one
(chance 50%; a tie counts as a miss). 95% intervals by bootstrap over items (2,000 resamples, seed 0).
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.coco import PhotoReader  # noqa: E402
from align.evaluation.bootstrap import percent_ci  # noqa: E402
from align.judges import load_judge, text_only_scores  # noqa: E402

DATA, OUT = ROOT / "data/sugarcrepe", ROOT / "results/sugarcrepe"
SUBSETS = ["replace_obj", "replace_att", "replace_rel", "swap_obj", "swap_att", "add_obj", "add_att"]
JUDGES = {"ours": "Ours (DINOv2-B + EmbeddingGemma + MLP)", "no layer": "Our towers, no layer",
          "sail": "SAIL (DINOv2-L + GTE-large + its layer)", "siglip": "SigLIP B/16", "clip": "CLIP ViT-B/32"}


def load_items():
    """{subset: [(photo file in val2014.zip, true caption, changed caption)]}"""
    items = {}
    for subset in SUBSETS:
        rows = json.loads((DATA / f"{subset}.json").read_text()).values()
        items[subset] = [(f"val2014/COCO_val2014_{int(r['filename'].split('.')[0]):012d}.jpg", r["caption"], r["negative_caption"])
                         for r in rows]
    return items


def all_texts(items):
    return sorted({t for rows in items.values() for _, a, b in rows for t in (a, b)})


def all_photos(items):
    return sorted({f for rows in items.values() for f, _, _ in rows})


@torch.no_grad()
def encode(name, device="cuda"):
    items = load_items()
    judge, texts, photos, read = load_judge(name, ROOT / "out", device), all_texts(items), all_photos(items), PhotoReader()
    out = {"texts": texts, "photos": photos, "max_tokens": judge.max_tokens}
    out["text"] = torch.cat([judge.embed_texts(texts[i:i + 4096]).cpu() for i in range(0, len(texts), 4096)])
    out["images"] = torch.cat([judge.embed_images([read(f) for f in photos[i:i + 256]]).cpu() for i in range(0, len(photos), 256)])
    if name == "ours":
        out["checkpoint"] = str(judge.checkpoint.relative_to(ROOT))
    (OUT / "emb").mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT / "emb" / f"{name.replace(' ', '_')}.pt")
    print(f"{name}: {len(texts)} texts, {len(photos)} photos")


def lm(device="cuda"):
    texts = all_texts(load_items())
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"texts": texts, "mean log-prob per token": text_only_scores(texts, device)}, OUT / "lm.pt")


def score():
    items = load_items()
    unit = lambda x: F.normalize(x.float(), dim=-1)
    results = {"judges": {}, "subsets": {s: {"n": len(items[s])} for s in SUBSETS}}
    for j, title in JUDGES.items():
        path = OUT / "emb" / f"{j.replace(' ', '_')}.pt"
        if not path.exists():
            continue
        saved = torch.load(path, weights_only=False)
        results["judges"][j] = title
        if j == "ours":
            results["checkpoint"] = saved["checkpoint"]
        text_row, photo_row = {t: i for i, t in enumerate(saved["texts"])}, {f: i for i, f in enumerate(saved["photos"])}
        texts, photos = unit(saved["text"]), unit(saved["images"])
        for s in SUBSETS:
            p = photos[[photo_row[f] for f, _, _ in items[s]]]
            a, b = texts[[text_row[t] for _, t, _ in items[s]]], texts[[text_row[t] for _, _, t in items[s]]]
            hits = (p * a).sum(1) > (p * b).sum(1)  # a tie counts as a miss
            results["subsets"][s][j] = {"accuracy": round(100 * hits.float().mean().item(), 2), "95% CI": percent_ci(hits)}
    if (OUT / "lm.pt").exists():
        saved = torch.load(OUT / "lm.pt", weights_only=False)
        row, logp = {t: i for i, t in enumerate(saved["texts"])}, saved["mean log-prob per token"]
        for s in SUBSETS:
            hits = logp[[row[t] for _, t, _ in items[s]]] > logp[[row[t] for _, _, t in items[s]]]
            results["subsets"][s]["text-only language model"] = {"accuracy": round(100 * hits.float().mean().item(), 2), "95% CI": percent_ci(hits)}
    (OUT / "scores.json").write_text(json.dumps(results, indent=1))
    columns = list(results["judges"]) + (["text-only language model"] if (OUT / "lm.pt").exists() else [])
    print(f"{'subset':12s} {'n':>5s} " + " ".join(f"{c[:10]:>10s}" for c in columns))
    for s in SUBSETS:
        print(f"{s:12s} {results['subsets'][s]['n']:5d} " + " ".join(f"{results['subsets'][s][c]['accuracy']:10.2f}" for c in columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["encode", "lm", "score"])
    parser.add_argument("judge", nargs="?", choices=list(JUDGES))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage == "encode":
        if args.judge is None:
            parser.error("encode needs a judge")
        encode(args.judge, args.device)
    elif args.stage == "lm":
        lm(args.device)
    else:
        score()


if __name__ == "__main__":
    main()
