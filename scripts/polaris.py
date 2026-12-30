"""Result 4: do the models rank captions the way people do? The Polaris test split (Wada et al., CVPR 2024).

Usage:
    python scripts/polaris.py cache                    # download the test split, run every tower once
    python scripts/polaris.py score <ckpt> ...         # -> results/polaris/scores.json

26,122 pairs of a real photo (2,738 photos) and a candidate caption, written by people or by ten captioning models,
each rated by people. A model's score for a pair is the cosine of photo and caption. Agreement with people: Kendall's
tau (variant c; b is saved too) between those scores and the ratings, over all pairs. Reference captions are not used.
Each tower's raw output is saved once (results/features/polaris/<tower>.pt); every trained layer is applied to them.
"""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.encoders import TEXT_ENCODERS, GTEEncoder, ImageEncoder, text_encoder_for, towers  # noqa: E402
from align.judges import CLIP  # noqa: E402
from align.model.sail import load_sail  # noqa: E402
from align.training.checkpoint import load_checkpoint, model_from_checkpoint  # noqa: E402

REPO, RAW, FEATURES, OUT = "yuwd/Polaris", ROOT / "data/polaris", ROOT / "results/features/polaris", ROOT / "results/polaris"


def load_pairs():
    """Distinct photos (as bytes), and per pair: its photo's index, the caption, the human rating"""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith("data/test-"))
    photos, index, pairs = [], {}, []
    for f in files:
        table = pq.read_table(hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW), columns=["cand", "img", "human_score"])
        for caption, image, rating in zip(table["cand"].to_pylist(), table["img"].to_pylist(), table["human_score"].to_pylist()):
            key = hashlib.sha1(image["bytes"]).hexdigest()
            if key not in index:
                index[key] = len(photos)
                photos.append(image["bytes"])
            pairs.append((index[key], caption.strip(), rating))
    return photos, pairs


def decode(photos, start=0, stop=None):
    from PIL import Image
    for raw in photos[start:stop]:  # a batch at a time: all photos decoded at once would not fit in memory
        photo = Image.open(io.BytesIO(raw))
        photo.draft("RGB", (512, 512))
        yield photo.convert("RGB")


@torch.no_grad()
def cache():
    FEATURES.mkdir(parents=True, exist_ok=True)
    photos, pairs = load_pairs()
    batches = lambda size: (list(decode(photos, i, i + size)) for i in range(0, len(photos), size))
    captions = [c for _, c, _ in pairs]
    torch.save({"photo of pair": torch.tensor([i for i, _, _ in pairs]), "human": torch.tensor([h for _, _, h in pairs]),
                "captions": captions}, FEATURES / "pairs.pt")
    for name, encoder in (("dinov2-base", lambda: ImageEncoder()), ("dinov2-large", lambda: ImageEncoder(name="facebook/dinov2-large"))):
        if not (FEATURES / f"{name}.pt").exists():
            e = encoder()
            torch.save(torch.cat([e(b) for b in batches(512)]).half(), FEATURES / f"{name}.pt")  # batches of 128, as the first run
            del e
    for name in TEXT_ENCODERS:
        if not (FEATURES / f"{name}.pt").exists():
            e = TEXT_ENCODERS[name]() if name != "gte-large" else GTEEncoder(by_length=True)
            torch.save(e(captions).half(), FEATURES / f"{name}.pt")
            del e
    if not (FEATURES / "clip.pt").exists():
        judge = CLIP()
        torch.save({"image": torch.cat([judge.embed_images(b) for b in batches(256)]).half().cpu(),
                    "text": judge.embed_texts(captions).half().cpu()}, FEATURES / "clip.pt")


def agreement(scores: torch.Tensor, human: torch.Tensor) -> dict:
    s, h = scores.cpu().numpy(), human.numpy()
    return {"kendall tau c": round(float(kendalltau(s, h, variant="c").statistic), 4),
            "kendall tau b": round(float(kendalltau(s, h, variant="b").statistic), 4)}


@torch.no_grad()
def score(checkpoints: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = torch.load(FEATURES / "pairs.pt", weights_only=True)
    photo, human = pairs["photo of pair"].cuda(), pairs["human"]
    tower = lambda name: torch.load(FEATURES / f"{name}.pt", weights_only=True).cuda().float()
    cosine = lambda image, text: (F.normalize(image, dim=-1)[photo] * F.normalize(text, dim=-1)).sum(1)
    base, large, gemma, gte = tower("dinov2-base"), tower("dinov2-large"), tower("embeddinggemma"), tower("gte-large")
    results = {"pairs": len(photo), "photos": int(photo.max()) + 1,
               "no layer: DINOv2-B CLS vs EmbeddingGemma": agreement(cosine(base[:, :768], gemma), human),
               "no layer: DINOv2-L CLS vs GTE-large": agreement(cosine(large[:, :1024], gte), human)}
    sail = load_sail().cuda()
    results["SAIL"] = agreement(cosine(sail.encode_image(large), sail.encode_text(gte)), human)
    clip = torch.load(FEATURES / "clip.pt", weights_only=True)
    results["CLIP ViT-B/32 (the model CLIPScore uses)"] = agreement(cosine(clip["image"].cuda().float(), clip["text"].cuda().float()), human)
    for path in checkpoints:
        ckpt = load_checkpoint(path, "cuda")
        model = model_from_checkpoint(ckpt).cuda().eval()
        text = tower(text_encoder_for(ckpt.get("towers", towers())))
        results[f"ours: {Path(path).parent.parent.name}/{Path(path).parent.name}"] = agreement(
            cosine(model.encode_image(base), model.encode_text(text)), human)
    (OUT / "scores.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["cache", "score"])
    parser.add_argument("checkpoints", nargs="*")
    args = parser.parse_args()
    cache() if args.stage == "cache" else score(args.checkpoints)


if __name__ == "__main__":
    main()
