"""Result 3, step 1: run the frozen image encoder over CC3M once, and keep only its outputs.

Usage:
    python scripts/cache_cc3m.py                      # train split -> results/features/cc3m/cc3m-train-<n>.pt
    python scripts/cache_cc3m.py --split validation
    python scripts/cache_cc3m.py --shards 1           # stop after one shard

CC3M comes as tar shards of photos and captions (pixparse/cc3m-wds on Hugging Face). One shard at a time:
download, encode with DINOv2-B (CLS + patch mean, 1536 numbers, float16), save, delete the photos. The captions are
kept as text, so the text encoder can run later (scripts/prepare_data.py) without the photos. A photo that fails to
decode is dropped and counted. Finished shards are skipped, so a run can be stopped and resumed.
"""

import argparse
import io
import queue
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.encoders import ImageEncoder  # noqa: E402
from align.encoders.image import preprocess  # noqa: E402

REPO, DOWNLOADS, OUT = "pixparse/cc3m-wds", ROOT / "data/cc3m", ROOT / "results/features/cc3m"
Image.MAX_IMAGE_PIXELS = None  # a few CC3M photos are huge; they are shrunk right away


def decode(raw: bytes) -> torch.Tensor | None:
    try:
        photo = Image.open(io.BytesIO(raw))
        photo.draft("RGB", (256, 256))  # lets the JPEG decoder skip detail that resizing would throw away
        return preprocess(photo.convert("RGB"))
    except Exception:
        return None  # broken photo: dropped and counted


def download(names: list[str], ready: queue.Queue, room: threading.Semaphore, workers: int):
    """Fetch several shards at once; `room` caps how many sit on disk, waiting or being encoded"""
    def one(name):
        room.acquire()
        for wait in (0, 10, 60):
            time.sleep(wait)
            try:
                return ready.put((name, hf_hub_download(REPO, name, repo_type="dataset", local_dir=DOWNLOADS)))
            except Exception as e:
                error = repr(e)[:150]
        room.release()
        print("download failed, will be retried on the next run:", name, error, flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, names))
    ready.put(None)


def read_shard(path: str) -> tuple[dict, dict]:
    """key -> photo bytes, key -> caption"""
    photos, captions = {}, {}
    with tarfile.open(path) as tar:
        for member in tar:
            key, _, extension = member.name.partition(".")
            if extension in ("jpg", "jpeg", "png", "webp"):
                photos[key] = tar.extractfile(member).read()
            elif extension == "txt":
                captions[key] = tar.extractfile(member).read().decode("utf-8", "replace").strip()
    return photos, captions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train", choices=["train", "validation"])
    parser.add_argument("--shards", type=int, default=None, help="stop after this many")
    parser.add_argument("--only", nargs="*", help="these shard names only (e.g. to check one against its saved piece)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--downloads", type=int, default=4, help="shards downloaded at the same time")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".tar") and args.split in f)
    names = [n for n in names if not args.only or Path(n).stem in args.only]
    todo = [n for n in names if not (args.out / f"{Path(n).stem}.pt").exists()][:args.shards]
    print(f"{len(names)} {args.split} shards, {len(todo)} to do", flush=True)

    encoder = ImageEncoder()
    ready, room = queue.Queue(), threading.Semaphore(args.downloads + 3)  # about 3.5 GB on disk at most
    threading.Thread(target=download, args=(todo, ready, room, args.downloads), daemon=True).start()
    with ThreadPoolExecutor(12) as pool:
        while (item := ready.get()) is not None:
            name, path = item
            photos, captions = read_shard(path)
            keys, features, kept = [k for k in photos if captions.get(k)], [], []
            for start in range(0, len(keys), args.batch_size):
                batch = keys[start:start + args.batch_size]
                pixels = list(pool.map(decode, (photos[k] for k in batch)))
                kept += [k for k, x in zip(batch, pixels) if x is not None]
                features.append(encoder.encode_pixels(torch.stack([x for x in pixels if x is not None])).half().cpu())
            image = torch.cat(features)
            assert len(image) == len(kept) and image.isfinite().all()
            out = args.out / f"{Path(name).stem}.pt"
            torch.save({"image": image, "keys": kept, "captions": [captions[k] for k in kept]}, out.with_suffix(".tmp"))
            out.with_suffix(".tmp").rename(out)  # a piece on disk is always complete
            Path(path).unlink()
            room.release()
            print(f"{name}: {len(kept)} kept, {len(photos) - len(kept)} dropped", flush=True)


if __name__ == "__main__":
    main()
