"""Data preparation: turn the saved CC3M pieces into flat arrays that training can read quickly.

Every split gets a folder where row i of each file belongs to the same image:
    image.npy               float16 (N, 1536)   image features
    keys.txt                                    CC3M image ids
    captions_original.txt                       one caption per line
    captions_{ib,sv,lla}.txt                    DreamLIP's captions (blank line if an image has none), train only
    text_<name>.npy         float16 (N, 768)    text features of captions_<name>.txt (EmbeddingGemma)
    text_<name>.<encoder>.npy                   the same from another text encoder (align/encoders/text.py)
"""

import os
import time
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap

from align.encoders import DEFAULT_TEXT_ENCODER, text_features_file

DREAMLIP_SETS = ("ib", "sv", "lla")  # InstructBLIP, ShareGPT4V, LLaVA


def read_dreamlip(path: Path) -> dict[str, list[str]]:
    """key -> [ib, sv, lla] captions, from the tab-separated file made by scripts/dreamlip_captions.py"""
    with open(path) as f:
        rows = (line.rstrip("\n").split("\t") for line in f)
        return {key: captions for key, *captions in rows}


def pack_pieces(pieces: list[Path], out_dir: Path, dreamlip: dict | None = None):
    """Join the pieces ({"image", "keys", "captions"} each) into one image.npy and one text file per caption set."""
    assert pieces, "no feature pieces found"
    out_dir.mkdir(parents=True, exist_ok=True)
    total = sum(len(torch.load(p, weights_only=True, mmap=True)["keys"]) for p in pieces)
    image_dim = torch.load(pieces[0], weights_only=True, mmap=True)["image"].shape[1]

    tmp = out_dir / "image.tmp.npy"
    image = open_memmap(tmp, mode="w+", dtype=np.float16, shape=(total, image_dim))
    keys, captions = [], {"original": []}
    if dreamlip is not None:
        captions |= {name: [] for name in DREAMLIP_SETS}

    for piece in pieces:
        data = torch.load(piece, weights_only=True)
        image[len(keys):len(keys) + len(data["keys"])] = data["image"].numpy()
        keys += data["keys"]
        captions["original"] += [" ".join(c.split()) for c in data["captions"]]  # one line each, no stray breaks
        if dreamlip is not None:
            for key in data["keys"]:
                for name, caption in zip(DREAMLIP_SETS, dreamlip.get(key, ("", "", ""))):
                    captions[name].append(caption)

    image.flush()
    for name, lines in {"keys": keys, **{f"captions_{n}": c for n, c in captions.items()}}.items():
        (out_dir / f"{name}.txt").write_text("".join(line + "\n" for line in lines))
    os.replace(tmp, out_dir / "image.npy")  # last, so image.npy only exists once everything is in place
    print(f"{out_dir.name}: {total:,} pairs from {len(pieces)} pieces -> {out_dir}")


def encode_captions(split_dir: Path, name: str, encoder, chunk: int = 50_000, text_encoder: str = DEFAULT_TEXT_ENCODER):
    """captions_<name>.txt -> text_<name>.npy (or text_<name>.<encoder>.npy). Takes hours for all of CC3M,
    so it can be stopped and resumed."""
    out = split_dir / text_features_file(name, text_encoder)
    if out.exists():
        print(f"{out} already exists")
        return
    captions = (split_dir / f"captions_{name}.txt").read_text().split("\n")[:-1]
    n = len(captions)
    assert n == len(np.load(split_dir / "image.npy", mmap_mode="r")), "captions and images differ in number"

    tmp, progress = out.with_suffix(".tmp.npy"), out.with_suffix(".progress")
    dim = getattr(encoder, "DIM", 768)  # numbers per caption; a plain function (as in the tests) gives EmbeddingGemma's
    done = int(progress.read_text()) if progress.exists() and tmp.exists() else 0
    text = open_memmap(tmp, mode="r+") if done else open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, dim))
    assert len(text) == n, f"{tmp} belongs to other captions; delete it and start again"

    start_time, start_row = time.time(), done
    while done < n:
        part = captions[done:done + chunk]
        filled = [i for i, caption in enumerate(part) if caption]
        features = np.zeros((len(part), dim), np.float16)  # images without a caption keep zeros
        if filled:
            features[filled] = encoder([part[i] for i in filled]).numpy()
        assert np.isfinite(features).all(), "the text encoder produced invalid numbers"
        text[done:done + len(part)] = features
        text.flush()
        done += len(part)
        progress.write_text(str(done))
        speed = (done - start_row) / (time.time() - start_time)
        print(f"{split_dir.name}/{name}: {done:,} / {n:,} captions ({speed:,.0f} per second)", flush=True)
    os.replace(tmp, out)
    progress.unlink(missing_ok=True)
