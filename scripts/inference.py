"""Use trained heads on your own images.

Usage:
    # find the photos in a folder that fit a description
    python scripts/inference.py --mode search --images photos/ --text "a dog on a beach"

    # how well does each caption fit one photo?
    python scripts/inference.py --mode score --images photo.jpg --text "a dog on a beach" "a cat on a sofa"

    # pick a label without any training on those labels
    python scripts/inference.py --mode classify --images photo.jpg --text dog cat car
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from align.inference import AlignInference  # noqa: E402

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_images(path: Path) -> list[Path]:
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
    if not files:
        sys.exit(f"error: no images found in {path}")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default="out/mlp/best.pt")
    parser.add_argument("--mode", choices=["search", "score", "classify"], default="search")
    parser.add_argument("--images", type=Path, required=True, help="an image, or a folder of images (search)")
    parser.add_argument("--text", nargs="+", required=True, help="search: one query; score: captions; classify: labels")
    parser.add_argument("--top_k", type=int, default=5, help="search: how many photos to show")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    images = find_images(args.images)
    if args.mode != "search" and len(images) > 1:
        parser.error(f"--mode {args.mode} works on one image, got {len(images)}")

    inf = AlignInference.from_checkpoint(args.ckpt, args.device)
    if args.mode == "search":
        results = [(str(path), score) for path, score in inf.search(" ".join(args.text), images, args.top_k)]
    elif args.mode == "score":
        results = list(zip(args.text, inf.similarity(images, args.text)[0].tolist()))
    else:
        results = list(inf.classify(images[0], args.text).items())

    for name, value in sorted(results, key=lambda r: r[1], reverse=True):
        print(f"{value:7.3f}  {name}")
