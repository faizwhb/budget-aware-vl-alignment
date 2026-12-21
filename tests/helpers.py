"""Shared helpers for the tests: tiny models and made-up features, all on CPU."""

from pathlib import Path

import numpy as np

from align.model import AlignConfig

IMAGE_DIM, TEXT_DIM = 12, 8


def small_config(**overrides) -> AlignConfig:
    return AlignConfig(**{**dict(image_dim=IMAGE_DIM, text_dim=TEXT_DIM, embed_dim=16, hidden_dim=32), **overrides})


def write_split(split_dir: Path, n: int, names=("original",), seed: int = 0) -> Path:
    """Pairs that can be aligned: image and text features are two different views of the same hidden numbers."""
    maps = np.random.default_rng(123)  # the same two views for every split
    to_image, to_text = maps.normal(size=(6, IMAGE_DIM)), maps.normal(size=(6, TEXT_DIM))
    hidden = np.random.default_rng(seed).normal(size=(n, 6))
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "image.npy", (hidden @ to_image).astype(np.float16))
    for i, name in enumerate(names):
        np.save(split_dir / f"text_{name}.npy", (hidden @ to_text + 100 * i).astype(np.float16))
    return split_dir
