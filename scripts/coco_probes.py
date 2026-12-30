"""Result 4: what does alignment cost within one modality? Linear probes on COCO, before and after the layer.

Usage:
    python scripts/coco_probes.py <ckpt> ...      # -> results/coco_probes.json (SAIL, and each of our checkpoints)

Probes are trained on Karpathy val and tested on Karpathy test (align/evaluation/probes.py; L2 chosen on a holdout of
val, a photo's 5 captions kept together):
    topic        which of 11 topics (align/data/coco.py), on the 4,930 test photos that have one: accuracy
    80 objects   which of COCO's 80 objects appear, all 5,000 photos: mean average precision
On photos and on captions separately. Before: the layer's own input (unit length), i.e. CLS + patch mean for photos
and the text tower's output for captions. After: the layer's output. Uses the features of scripts/sail_coco.py and
scripts/ours_coco.py.

And what alignment buys, on the same photos:
    across modalities   a topic probe trained on captions and tested on photos, and the other way round
                        (scripts/sail_coco.py). Before needs one size on both sides: the CLS token alone, against
                        a text tower of the same width (DINOv2-L x GTE-large, DINOv2-B x EmbeddingGemma)
    mutual kNN@10, CKA  how alike the two spaces are, test photos against their first captions (chance 10 / 4,999)
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.coco import karpathy_split, topic_labels  # noqa: E402
from align.encoders import text_encoder_for, towers  # noqa: E402
from align.evaluation.bootstrap import percent_ci  # noqa: E402
from align.evaluation.probes import linear_probe, mean_average_precision  # noqa: E402
from align.evaluation.similarity import cka, mutual_knn  # noqa: E402
from align.model.sail import load_sail  # noqa: E402
from align.training.checkpoint import load_checkpoint, model_from_checkpoint  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from ours_coco import caption_features, features as our_features  # noqa: E402
from sail_coco import cross_modal_probes  # noqa: E402

OUT = ROOT / "results/coco_probes.json"


def labels(split: str):
    objects, topic, _ = topic_labels(karpathy_split(split).ids)
    return objects.cuda(), topic.cuda()


def probes(image: dict, text: dict) -> dict:
    """image / text: {"val": (n, d), "test": (n, d)} -> topic accuracy and 80-object mAP, photos and captions"""
    (objects_val, topic_val), (objects_test, topic_test) = labels("val"), labels("test")
    per_caption = lambda t: t.repeat_interleave(5, dim=0)
    has, has_test = topic_val >= 0, topic_test >= 0
    out = {}
    for side, x, group, expand in (("photos", image, 1, lambda t: t), ("captions", text, 5, per_caption)):
        keep_val, keep_test = expand(has), expand(has_test)
        topic = linear_probe(x["val"][keep_val], expand(topic_val)[keep_val], group=group)
        hits = (topic(x["test"][keep_test]).argmax(1) == expand(topic_test)[keep_test]).cpu()
        groups = torch.arange(int(has_test.sum())).repeat_interleave(group)
        objects = linear_probe(x["val"], expand(objects_val), multi_label=True, group=group)
        out[side] = {"topic accuracy": round(100 * hits.float().mean().item(), 2), "topic accuracy 95% CI": percent_ci(hits, groups),
                     "80-object mAP": round(100 * mean_average_precision(objects(x["test"]), expand(objects_test)), 2)}
    return out


def across(spaces: dict, device: str = "cuda") -> dict:
    """spaces: {"val": {name: (image, text)}, "test": {...}} -> cross-modal probes, mutual kNN@10 and CKA per space"""
    spaces = {s: {name: (F.normalize(i, dim=-1), F.normalize(t, dim=-1)) for name, (i, t) in spaces[s].items()} for s in spaces}
    probes_across, _ = cross_modal_probes(spaces, device, spaces=list(spaces["test"]))
    out = {}
    for name, (image, text) in spaces["test"].items():
        first = text[::5]  # each photo's first caption
        out[name] = probes_across[name] | {
            "mutual kNN@10": round(mutual_knn(image, first), 4), "CKA": round(cka(image, first), 4)}
    return out


@torch.no_grad()
def encode(f, x):
    return f(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", help="our trained layers (out/<run>/seed<n>/best.pt)")
    checkpoints = parser.parse_args().checkpoints
    results = {}
    sail, split = load_sail().cuda(), {}
    for s in ("val", "test"):
        v, t = (x.cuda() for x in torch.load(ROOT / f"results/sail/features_{s}.pt", weights_only=True))
        split[s] = {"before": (F.normalize(v, dim=-1), F.normalize(t, dim=-1)), "after": (encode(sail.encode_image, v), encode(sail.encode_text, t))}
    results["SAIL"] = {when: probes({s: split[s][when][0] for s in split}, {s: split[s][when][1] for s in split}) for when in ("before", "after")}
    cls = {s: torch.load(ROOT / f"results/sail/features_{s}.pt", weights_only=True) for s in ("val", "test")}
    results["SAIL"]["across modalities"] = across({s: {"no layer": (cls[s][0][:, :1024].cuda().float(), cls[s][1].cuda().float()),
                                                       "trained layer": split[s]["after"]} for s in split})
    print("SAIL", results["SAIL"], flush=True)

    ours = {s: our_features(s)[0] for s in ("val", "test")}
    results["ours"] = {}
    for path in checkpoints:
        ckpt = load_checkpoint(path, "cuda")
        model = model_from_checkpoint(ckpt).cuda().eval()
        encoder = text_encoder_for(ckpt.get("towers", towers()))
        text = {s: caption_features(s, encoder) for s in ("val", "test")}
        name = f"{Path(path).parent.parent.name}/{Path(path).parent.name}"
        key = f"before ({encoder})"
        if key not in results["ours"]:
            results["ours"][key] = probes({s: F.normalize(ours[s], dim=-1) for s in ours}, {s: F.normalize(text[s], dim=-1) for s in text})
            cls_width = ours["test"].shape[1] // 2  # CLS first, then the patch mean
            if text["test"].shape[1] == cls_width:
                results["ours"][key]["across modalities"] = across({s: {"no layer": (ours[s][:, :cls_width], text[s])} for s in ours})["no layer"]
        after = {s: (encode(model.encode_image, ours[s]), encode(model.encode_text, text[s])) for s in ours}
        results["ours"][name] = probes({s: after[s][0] for s in after}, {s: after[s][1] for s in after})
        results["ours"][name]["across modalities"] = across({s: {"trained layer": after[s]} for s in after})["trained layer"]
        print(name, results["ours"][name], flush=True)
    OUT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
