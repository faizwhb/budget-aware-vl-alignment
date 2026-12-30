"""Result 4: ImageNet-1k, before and after alignment. What do the image features still know, and can text name them?

Usage:
    python scripts/imagenet.py cache                    # DINOv2-B and -L over ImageNet -> results/features/imagenet/
    python scripts/imagenet.py score ours <ckpt> ...    # our layers -> results/imagenet/ours.json
    python scripts/imagenet.py score sail               # SAIL's layer -> results/imagenet/sail.json

Data (ILSVRC/imagenet-1k on Hugging Face; its terms must be accepted): all 50,000 validation images, and 30 of the 294
training files, evenly spaced (130,732 images, every class). Same preprocessing as everywhere: CLS + patch mean.
    linear probe   logistic regression on the training images, tested on validation; the L2 penalty is chosen on
                   the last 10% of the training images (all 1,000 classes appear there). Features are standardised.
                   Before: the raw image features. After: the trained layer's output.
    zero-shot      each class named by "a photo of a {class}.", through the text side; the closest class wins.
                   Before: the image CLS token against the raw text feature, no layer (chance 0.1%).
Every accuracy comes with a 95% bootstrap interval over the validation images.
"""

import argparse
import ast
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.encoders import TEXT_ENCODERS, GTEEncoder, ImageEncoder, text_encoder_for, towers  # noqa: E402
from align.evaluation.bootstrap import percent_ci  # noqa: E402
from align.model.sail import load_sail  # noqa: E402
from align.training.checkpoint import load_checkpoint, model_from_checkpoint  # noqa: E402

REPO, RAW, FEATURES, OUT = "ILSVRC/imagenet-1k", ROOT / "data/imagenet", ROOT / "results/features/imagenet", ROOT / "results/imagenet"
TRAIN_FILES = 30  # evenly spaced, of 294
L2_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
PROMPT = "a photo of a {}."


@torch.inference_mode()
def cache():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    from align.encoders.image import preprocess

    def decode(raw):
        photo = Image.open(io.BytesIO(raw))
        photo.draft("RGB", (256, 256))
        return preprocess(photo.convert("RGB"))

    FEATURES.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    api.auth_check(REPO, repo_type="dataset")  # fails clearly if the terms are not accepted
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
    val, train = ([f for f in files if Path(f).name.startswith(s)] for s in ("validation", "train"))
    train = [train[round(i * len(train) / TRAIN_FILES)] for i in range(TRAIN_FILES)]
    get = lambda f: hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
    get("classes.py")
    todo = [f for f in val + train if not (FEATURES / f"{Path(f).stem}.pt").exists()]
    print(f"{len(todo)} files to do", flush=True)
    encoders = {"base": ImageEncoder(), "large": ImageEncoder(name="facebook/dinov2-large")}
    room = threading.Semaphore(4)  # at most four files downloaded ahead

    def fetch(f):
        room.acquire()
        return get(f)
    with ThreadPoolExecutor(2) as downloads, ThreadPoolExecutor(12) as pool:
        for job in [downloads.submit(fetch, f) for f in todo]:
            path = Path(job.result())
            table = pq.read_table(path, columns=["image", "label"])
            raw, label = [r["bytes"] for r in table["image"].to_pylist()], torch.tensor(table["label"].to_pylist())
            assert label.min() >= 0 and label.max() < 1000 and len(label.unique()) > 700, "file is not a random mix of classes"
            features = {name: [] for name in encoders}
            for start in range(0, len(raw), 128):
                pixels = torch.stack(list(pool.map(decode, raw[start:start + 128])))
                for name, encoder in encoders.items():
                    features[name].append(encoder.encode_pixels(pixels).half().cpu())
            features = {name: torch.cat(v) for name, v in features.items()}
            out = FEATURES / f"{path.stem}.pt"
            torch.save({**features, "label": label}, out.with_suffix(".tmp"))
            out.with_suffix(".tmp").rename(out)
            if path.name.startswith("train"):
                path.unlink()  # train photos are not needed again; validation photos stay, for figures
            room.release()
            print(f"{path.name}: {len(label)} photos", flush=True)


def load(split: str, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    parts = [torch.load(f, weights_only=True) for f in sorted(FEATURES.glob(f"{split}-*.pt"))]
    return torch.cat([p[key] for p in parts]).cuda().float(), torch.cat([p["label"] for p in parts]).cuda()


def class_names() -> list[str]:
    """The dataset's own class order; the first of each class's names ("tench, Tinca tinca" -> "tench")"""
    source = (RAW / "classes.py").read_text()
    table = ast.literal_eval(source[source.index("OrderedDict(") + len("OrderedDict("):source.rindex(")")].strip())
    assert len(table) == 1000
    return [names.split(",")[0].strip() for names in table.values()]


def fit(x, y, l2, steps=150):
    """Softmax regression, full batch L-BFGS (convex, so no seed)"""
    W = torch.zeros(x.shape[1], 1000, device=x.device, requires_grad=True)
    b = torch.zeros(1000, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([W, b], max_iter=steps, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x @ W + b, y) + l2 * W.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    return W.detach(), b.detach()


def linear_probe(x_train, y_train, x_val, y_val) -> dict:
    mean, std = x_train.mean(0), x_train.std(0).clamp_min(1e-6)
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
    cut = int(0.9 * len(x_train))
    accuracy = lambda W, b, x, y: ((x @ W + b).argmax(1) == y).float().mean().item()
    held_out = {l2: accuracy(*fit(x_train[:cut], y_train[:cut], l2), x_train[cut:], y_train[cut:]) for l2 in L2_GRID}
    best = max(held_out, key=held_out.get)
    W, b = fit(x_train, y_train, best)
    hits = ((x_val @ W + b).argmax(1) == y_val).cpu()
    return {"top-1": round(100 * hits.float().mean().item(), 2), "top-1 95% CI": percent_ci(hits), "l2": best,
            "held-out top-1 per l2": {str(k): round(100 * v, 2) for k, v in held_out.items()}}


def zero_shot(image, text, y_val) -> dict:
    """image (N, D), text (1000, D), both unit length"""
    top5 = (image @ text.T).topk(5, dim=1).indices
    hits, hits5 = (top5[:, 0] == y_val).cpu(), (top5 == y_val[:, None]).any(1).cpu()
    return {"top-1": round(100 * hits.float().mean().item(), 2), "top-1 95% CI": percent_ci(hits),
            "top-5": round(100 * hits5.float().mean().item(), 2)}


@torch.no_grad()
def in_chunks(f, x, size=8192):
    return torch.cat([f(x[i:i + size]) for i in range(0, len(x), size)])


def score(who: str, checkpoints: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    key = "base" if who == "ours" else "large"
    x_train, y_train = load("train", key)
    x_val, y_val = load("validation", key)
    prompts = [PROMPT.format(name) for name in class_names()]
    results = {"train images": len(x_train), "validation images": len(x_val), "prompt": PROMPT.format("{class}"),
               "before: raw image features, linear probe": linear_probe(x_train, y_train, x_val, y_val)}
    print("before", results["before: raw image features, linear probe"], flush=True)

    if who == "sail":
        layer = load_sail().cuda()
        with torch.no_grad():
            raw_text = GTEEncoder()(prompts).cuda()
        runs = {"sail": (layer.encode_image, layer.encode_text, raw_text)}
    else:
        runs, raw_text = {}, None
        for path in checkpoints:
            ckpt = load_checkpoint(path, "cuda")
            model = model_from_checkpoint(ckpt).cuda().eval()
            encoder = text_encoder_for(ckpt.get("towers", towers()))
            with torch.no_grad():
                text = TEXT_ENCODERS[encoder]()(prompts).cuda()
            raw_text = text if raw_text is None and encoder == "embeddinggemma" else raw_text
            runs[f"{Path(path).parent.parent.name}/{Path(path).parent.name}"] = (model.encode_image, model.encode_text, text)

    for name, (encode_image, encode_text, text) in runs.items():
        train_out, val_out = in_chunks(encode_image, x_train), in_chunks(encode_image, x_val)
        with torch.no_grad():
            class_text = encode_text(text)
        results[f"after ({name}): layer output, linear probe"] = linear_probe(train_out, y_train, val_out, y_val)
        results[f"after ({name}): zero-shot"] = zero_shot(val_out, class_text, y_val)
        print(name, results[f"after ({name}): layer output, linear probe"], results[f"after ({name}): zero-shot"], flush=True)
    if raw_text is not None:  # no layer: the CLS token against the raw text feature, both the same size here
        cls = F.normalize(x_val[:, :raw_text.shape[1]], dim=-1)
        results["before: zero-shot, no layer (CLS token against the raw text feature)"] = zero_shot(cls, F.normalize(raw_text, dim=-1), y_val)
    (OUT / f"{who}.json").write_text(json.dumps(results, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["cache", "score"])
    parser.add_argument("who", nargs="?", choices=["ours", "sail"])
    parser.add_argument("checkpoints", nargs="*")
    args = parser.parse_args()
    cache() if args.stage == "cache" else score(args.who, args.checkpoints)


if __name__ == "__main__":
    main()
