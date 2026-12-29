"""Prepare the CC3M features for training: join the saved pieces, then encode the captions.

Usage:
    python scripts/prepare_data.py                                 # both splits, original captions
    python scripts/prepare_data.py --captions original ib sv lla   # also DreamLIP's captions (train only)
    python scripts/prepare_data.py --max_pieces 10 --out_dir data/cc3m_small   # a small set for trying things out
    python scripts/prepare_data.py --text_encoder gte-large      # the same captions through another text encoder

Expects the pieces written by scripts/cache_cc3m.py (and, for DreamLIP captions, scripts/dreamlip_captions.py). Finished steps are skipped, so it can be stopped and resumed.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.prepare import encode_captions, pack_pieces, read_dreamlip  # noqa: E402
from align.encoders import TEXT_ENCODERS, GTEEncoder  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pieces_dir", type=Path, default=ROOT / "results/features/cc3m")
    parser.add_argument("--dreamlip", type=Path, default=ROOT / "results/captions/dreamlip_short.tsv")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "data/cc3m_features")
    parser.add_argument("--captions", nargs="+", default=["original"], choices=["original", "ib", "sv", "lla"])
    parser.add_argument("--max_pieces", type=int, default=None, help="use only the first N training pieces")
    parser.add_argument("--text_encoder", default="embeddinggemma", choices=TEXT_ENCODERS,
                        help="which text encoder's features to write (the photos are shared by all)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    train_dir, val_dir = args.out_dir / "train", args.out_dir / "val"
    if not (train_dir / "image.npy").exists():
        pieces = sorted(args.pieces_dir.glob("cc3m-train-*.pt"))[:args.max_pieces]
        pack_pieces(pieces, train_dir, read_dreamlip(args.dreamlip))
    if not (val_dir / "image.npy").exists():
        pack_pieces(sorted(args.pieces_dir.glob("cc3m-validation-*.pt")), val_dir)

    encoder = GTEEncoder(args.device, by_length=True) if args.text_encoder == "gte-large" else TEXT_ENCODERS[args.text_encoder](args.device)
    encode_captions(val_dir, "original", encoder, text_encoder=args.text_encoder)
    for name in args.captions:
        encode_captions(train_dir, name, encoder, text_encoder=args.text_encoder)
