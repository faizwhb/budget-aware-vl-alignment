"""Result 1: two frozen encoders that never saw each other's data, before and after SAIL's trained layer, on COCO.

Usage:
    python scripts/sail_coco.py            # -> results/sail/coco.json, results/sail/figure_data.json

    photo   -> DINOv2-L  (frozen, images only) -> CLS + patch mean (2048,)
    caption -> GTE-large (frozen, text only)   -> first token      (1024,)

Three ways to compare them, on COCO Karpathy test (5,000 photos, 25,000 captions):
    no layer         DINOv2-L's CLS token (1024,) against GTE's first token (1024,): the same size, so cosine works
    untrained layer  SAIL's layer with random weights (seed 0): does the architecture alone do anything?
    trained layer    SAIL's released weights

And two questions (recall by collection size has its own script, scripts/sail_recall_by_size.py):
    1. Search: photo -> caption and caption -> photo R@1, 5, 10.
    2. Shared meaning: a topic classifier trained on one modality (Karpathy val), tested on the other (Karpathy test).

Both encoders run once; their outputs are saved in results/sail/features_{val,test}.pt.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.coco import PhotoReader, karpathy_split, openly_licensed, topic_labels  # noqa: E402
from align.encoders import GTEEncoder, ImageEncoder  # noqa: E402
from align.evaluation.probes import accuracy, fit_linear, linear_probe  # noqa: E402
from align.evaluation.bootstrap import percent_ci  # noqa: E402
from align.evaluation.retrieval import coco_recall, coco_recall_ci, owner  # noqa: E402
from align.model.sail import SAILLayer, load_sail  # noqa: E402

OUT = ROOT / "results/sail"
SEARCH_TOPICS = ["animal", "vehicle", "food", "sports", "furniture", "outdoor"]  # one example caption each, for the gif


def features(split: str, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(5000, 2048) photo features, (25000, 1024) caption features; encoded once, then read from disk"""
    path = OUT / f"features_{split}.pt"
    if not path.exists():
        data, photos = karpathy_split(split), PhotoReader()
        image = ImageEncoder(device, name="facebook/dinov2-large")([photos(f) for f in data.files], batch_size=64)
        del photos
        text = GTEEncoder(device)(data.captions)
        assert image.shape == (5000, 2048) and text.shape == (25000, 1024)
        assert image.isfinite().all() and text.isfinite().all()
        torch.save((image, text), path)
    return torch.load(path, weights_only=True)


@torch.no_grad()
def spaces(device: str) -> dict:
    """{split: {"no layer" | "untrained layer" | "trained layer": (photos, captions)}}, all unit length"""
    torch.manual_seed(0)
    untrained, trained = SAILLayer().to(device).eval(), load_sail().to(device)
    out = {}
    for split in ("val", "test"):
        image, text = (x.to(device) for x in features(split, device))
        out[split] = {"no layer": (F.normalize(image[:, :1024], dim=-1), F.normalize(text, dim=-1)),  # CLS vs first token
                      "untrained layer": (untrained.encode_image(image), untrained.encode_text(text)),
                      "trained layer": (trained.encode_image(image), trained.encode_text(text))}
    return out


def mean_cosines(image: torch.Tensor, text: torch.Tensor) -> dict:
    """Mean cosine of a photo with its own captions, and with every other caption"""
    similarity = image @ text.T
    own = similarity[owner(len(text), text.device), torch.arange(len(text), device=text.device)]
    others = (similarity.sum() - own.sum()) / (similarity.numel() - own.numel())
    return {"mean cosine, own captions": round(own.mean().item(), 5), "mean cosine, other captions": round(others.item(), 5)}


def cross_modal_probes(sp: dict, device: str, spaces=("no layer", "trained layer")) -> dict:
    """Topic probes (11 topics) trained on captions and tested on photos, and the other way round"""
    val, test = karpathy_split("val"), karpathy_split("test")
    _, y_val, names = topic_labels(val.ids)
    _, y_test, _ = topic_labels(test.ids)
    y_val, y_test = y_val.to(device), y_test.to(device)
    k_val, k_test = y_val >= 0, y_test >= 0  # photos with a topic (not only people)
    per_caption = lambda t: t.repeat_interleave(5)
    out = {"photos with a topic in test": int(k_test.sum()),
           "commonest topic (always answer the commonest topic in val)": round(100 * (y_test[k_test] == y_val[k_val].mode().values).float().mean().item(), 2)}
    for space in spaces:
        (image_val, text_val), (image_test, text_test) = sp["val"][space], sp["test"][space]
        on_photos = linear_probe(image_val[k_val], y_val[k_val])
        on_captions = linear_probe(text_val[per_caption(k_val)], per_caption(y_val)[per_caption(k_val)], group=5)
        photo_hits = on_captions(image_test[k_test]).argmax(1) == y_test[k_test]
        caption_hits = on_photos(text_test[per_caption(k_test)]).argmax(1) == per_caption(y_test)[per_caption(k_test)]
        out[space] = {
            "trained on captions, tested on photos": round(100 * photo_hits.float().mean().item(), 2),
            "trained on captions, tested on photos 95% CI": percent_ci(photo_hits.cpu()),
            "trained on photos, tested on captions": round(100 * caption_hits.float().mean().item(), 2),
            "trained on photos, tested on captions 95% CI": percent_ci(caption_hits.cpu(), torch.arange(int(k_test.sum())).repeat_interleave(5))}
    return out, names


def histogram(x: torch.Tensor, limit: float, bins: int = 36) -> list[float]:
    counts, _ = np.histogram(x.cpu().numpy(), bins=bins, range=(-limit, limit))
    return (counts / counts.sum()).round(4).tolist()


def animal_or_vehicle_line(sp: dict, device: str, names: list[str]) -> dict:
    """One line fitted on val captions to tell animal from vehicle (L2 1e-3, fixed), then applied to test photos.
    Which side of the line does each photo fall on?"""
    _, y_val, _ = topic_labels(karpathy_split("val").ids)
    _, y_test, _ = topic_labels(karpathy_split("test").ids)
    y_val, y_test = y_val.to(device).repeat_interleave(5), y_test.to(device)
    animal, vehicle = names.index("animal"), names.index("vehicle")
    out = {}
    for space in ("no layer", "trained layer"):
        captions = sp["val"][space][1]
        keep, scale = (y_val == animal) | (y_val == vehicle), captions.std()
        predict = fit_linear(captions[keep] / scale, (y_val[keep] == vehicle).long(), 1e-3)
        side = lambda z: (lambda logits: logits[:, 1] - logits[:, 0])(predict(z / scale))  # > 0: "vehicle"
        image_test, text_test = sp["test"][space]
        out[space] = {}
        for kind, z in (("photos", image_test), ("captions", text_test[::5])):  # one caption per photo
            a, v = side(z[y_test == animal]), side(z[y_test == vehicle])
            limit = float(torch.cat([a, v]).abs().max()) * 1.02
            out[space][kind] = {"correct side": round(100 * ((a < 0).sum() + (v > 0).sum()).item() / (len(a) + len(v)), 2),
                                "histogram range": limit, "animal": histogram(a, limit), "vehicle": histogram(v, limit)}
        out[space]["test photos"] = {"animal": int((y_test == animal).sum()), "vehicle": int((y_test == vehicle).sum())}
    return out


def example_searches(sp: dict, names: list[str]) -> dict:
    """For the gif: one caption per topic, drawn at random (seed 7), searched among the openly licensed test photos.
    Only these may be shown in public, so both the photos shown and the ranks come from this collection."""
    test = karpathy_split("test")
    _, topic, _ = topic_labels(test.ids)
    pool = torch.tensor(openly_licensed(test.ids))
    rng, searches = np.random.default_rng(7), []
    for name in SEARCH_TOPICS:
        i = int(rng.choice(pool[topic[pool] == names.index(name)].numpy()))
        search = {"photo": i, "file": test.files[i], "coco id": test.ids[i], "topic": name, "caption": test.captions[5 * i]}
        for space in ("no layer", "trained layer"):
            image, text = sp["test"][space]
            scores = (image @ text[5 * i]).cpu()[pool]  # its first caption against every photo in the collection
            own = scores[pool == i]
            search[space] = {"top 4": pool[scores.topk(4).indices].tolist(),
                             "rank of its own photo": int((scores >= own).sum())}  # 1 = first; ties count as misses
        searches.append(search)
    return {"collection": len(pool), "searches": searches}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sp = spaces(args.device)

    results = {"search": {space: coco_recall(image, text) | coco_recall_ci(image, text) | mean_cosines(image, text)
                          for space, (image, text) in sp["test"].items()}}
    results["cross-modal topic probes"], names = cross_modal_probes(sp, args.device)
    line = animal_or_vehicle_line(sp, args.device, names)
    results["animal or vehicle line (% on the correct side)"] = {
        space: {kind: line[space][kind]["correct side"] for kind in ("photos", "captions")} | {"test photos": line[space]["test photos"]}
        for space in line}

    (OUT / "coco.json").write_text(json.dumps(results, indent=1))
    figure_data = {"line": line, **example_searches(sp, names)}
    (OUT / "figure_data.json").write_text(json.dumps(figure_data, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
