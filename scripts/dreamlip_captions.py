"""Result 3, Exp 2: DreamLIP's model-written captions for CC3M, matched to our photos by key.

Usage:
    python scripts/dreamlip_captions.py      # -> results/captions/dreamlip_short.tsv

DreamLIP (Zheng et al., ECCV 2024) re-captioned CC3M with three captioning models. Input: data/dreamlip/data/cc3m.csv,
which holds a short and a long caption from each model per photo. Kept here: the three short ones, one line per photo:
    key <tab> InstructBLIP <tab> ShareGPT4V <tab> LLaVA
Only the first row of a key that appears twice is kept. scripts/prepare_data.py reads this file.
Also printed: how many of our cached photos (scripts/cache_cc3m.py) have DreamLIP captions.
"""

import argparse
import csv
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE, PIECES, OUT = ROOT / "data/dreamlip/data/cc3m.csv", ROOT / "results/features/cc3m", ROOT / "results/captions/dreamlip_short.tsv"
COLUMNS = ("shortIB_captions", "shortSV_captions", "shortLLA_captions")
csv.field_size_limit(10**9)  # some rows hold very long captions


def one_line(text: str) -> str:
    return " ".join(text.split())  # tabs and line breaks would break the file format


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    ours = {}
    pieces = sorted(PIECES.glob("cc3m-train-*.pt"))
    for piece in pieces:
        d = torch.load(piece, weights_only=True)
        ours.update(zip(d["keys"], d["captions"]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = found = same_original = blank = 0
    seen = set()
    with open(SOURCE, newline="", errors="replace") as source, open(OUT.with_suffix(".tmp"), "w") as out:
        for row in csv.DictReader(source):
            rows += 1
            key, captions = row["key"], [one_line(row[c] or "") for c in COLUMNS]
            if key in seen:
                continue
            seen.add(key)
            blank += not all(captions)
            out.write("\t".join([key, *captions]) + "\n")
            if key in ours:
                found += 1
                same_original += one_line(row["raw_caption"]).lower() == one_line(ours[key]).lower()
    OUT.with_suffix(".tmp").rename(OUT)
    print(f"{rows:,} rows, {rows - len(seen):,} repeated keys, {blank:,} with a missing short caption")
    print(f"our {len(pieces)} pieces: {len(ours):,} photos, {found:,} have DreamLIP captions ({found / len(ours):.2%}), "
          f"{same_original:,} with the same original caption")


if __name__ == "__main__":
    main()
