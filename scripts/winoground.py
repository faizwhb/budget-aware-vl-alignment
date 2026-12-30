"""Result 6, checked against a published benchmark: Winoground (Thrush et al., CVPR 2022).

Usage:
    python scripts/winoground.py encode <judge>   # -> results/winoground/emb/<judge>.pt  (ours | no layer | sail | siglip | clip)
    python scripts/winoground.py score            # -> results/winoground/scores.json

Data: facebook/winoground on Hugging Face (gated: accept its licence first), in data/winoground/: data/examples.jsonl
and data/images.zip. 400 examples, each two photos and two captions with the same words in a different order
("an old person kisses a young person" / "a young person kisses an old person"). The images may be used for evaluation
but not shown again, so no figure here shows them.

Winoground's three scores, with s = cosine similarity (a tie counts as a miss):
    text    each photo prefers its own caption:  s(c0, i0) > s(c1, i0)  and  s(c1, i1) > s(c0, i1)   chance 25%
    image   each caption prefers its own photo:  s(c0, i0) > s(c0, i1)  and  s(c1, i1) > s(c1, i0)   chance 25%
    group   both                                                                                    chance 16.67%
Also per kind of swap (Winoground's collapsed tag: Object, Relation, Both). A text-only model can't take this test:
both captions are true of one of the two photos. 95% intervals by bootstrap over examples (2,000 resamples, seed 0).
"""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.evaluation.bootstrap import percent_ci  # noqa: E402
from align.judges import load_judge  # noqa: E402

DATA, OUT = ROOT / "data/winoground/data", ROOT / "results/winoground"
JUDGES = {"ours": "Ours (DINOv2-B + EmbeddingGemma + MLP)", "no layer": "Our towers, no layer",
          "sail": "SAIL (DINOv2-L + GTE-large + its layer)", "siglip": "SigLIP B/16", "clip": "CLIP ViT-B/32"}


def load_examples():
    return [json.loads(line) for line in (DATA / "examples.jsonl").read_text().splitlines() if line.strip()]


@torch.no_grad()
def encode(name, device="cuda"):
    examples = load_examples()
    judge = load_judge(name, ROOT / "out", device)
    with zipfile.ZipFile(DATA / "images.zip") as z:
        read = lambda key: Image.open(io.BytesIO(z.read(f"images/{key}.png"))).convert("RGB")
        photos = [read(x[f"image_{k}"]) for x in examples for k in (0, 1)]  # i0, i1 of example 0, then example 1, ...
    captions = [x[f"caption_{k}"] for x in examples for k in (0, 1)]
    out = {"ids": [x["id"] for x in examples], "max_tokens": judge.max_tokens,
           "images": torch.cat([judge.embed_images(photos[i:i + 64]).cpu() for i in range(0, len(photos), 64)]),
           "text": judge.embed_texts(captions).cpu()}
    if name == "ours":
        out["checkpoint"] = str(judge.checkpoint.relative_to(ROOT))
    (OUT / "emb").mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT / "emb" / f"{name.replace(' ', '_')}.pt")
    print(f"{name}: {len(examples)} examples")


def score():
    examples = load_examples()
    tags = [x["collapsed_tag"] for x in examples]
    results = {"judges": {}, "examples": len(examples), "by tag": {t: tags.count(t) for t in sorted(set(tags))},
               "chance": {"text": 25.0, "image": 25.0, "group": 16.67}, "scores": {}}
    for j, title in JUDGES.items():
        path = OUT / "emb" / f"{j.replace(' ', '_')}.pt"
        if not path.exists():
            continue
        saved = torch.load(path, weights_only=False)
        assert saved["ids"] == [x["id"] for x in examples]
        results["judges"][j] = title
        if j == "ours":
            results["checkpoint"] = saved["checkpoint"]
        image = F.normalize(saved["images"].float(), dim=-1).view(len(examples), 2, -1)
        text = F.normalize(saved["text"].float(), dim=-1).view(len(examples), 2, -1)
        s = torch.einsum("ncd,nid->nci", text, image)  # s[n, caption, image]
        text_ok = (s[:, 0, 0] > s[:, 1, 0]) & (s[:, 1, 1] > s[:, 0, 1])
        image_ok = (s[:, 0, 0] > s[:, 0, 1]) & (s[:, 1, 1] > s[:, 1, 0])
        group_ok = text_ok & image_ok
        r = results["scores"][j] = {}
        for name, hits in (("text", text_ok), ("image", image_ok), ("group", group_ok)):
            r[name] = round(100 * hits.float().mean().item(), 2)
            r[f"{name} 95% CI"] = percent_ci(hits)
            r[f"{name} by tag"] = {t: round(100 * hits[[k for k, x in enumerate(tags) if x == t]].float().mean().item(), 2)
                                   for t in sorted(set(tags))}
    (OUT / "scores.json").write_text(json.dumps(results, indent=1))
    print(f"{'judge':10s} {'text':>7s} {'image':>7s} {'group':>7s}")
    for j, r in results["scores"].items():
        print(f"{j:10s} {r['text']:7.2f} {r['image']:7.2f} {r['group']:7.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["encode", "score"])
    parser.add_argument("judge", nargs="?", choices=list(JUDGES))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage == "encode":
        if args.judge is None:
            parser.error("encode needs a judge")
        encode(args.judge, args.device)
    else:
        score()


if __name__ == "__main__":
    main()
