"""Serves random batches of (image features, text features)."""

from pathlib import Path

import numpy as np
import torch

from align.encoders import DEFAULT_TEXT_ENCODER, text_features_file


class PairLoader:
    """Reads the arrays made by align/data/prepare.py. Row i of the image array belongs with row i of the text array."""

    def __init__(self, split_dir: str | Path, batch_size: int, captions: list[str] = ("original",), rows: str = "",
                 seed: int = 0, device: str = "cpu", text_encoder: str = DEFAULT_TEXT_ENCODER):
        split_dir = Path(split_dir)
        # memmap: the arrays stay on disk and only the rows we ask for are read (all of CC3M is ~13 GB)
        self.image = np.load(split_dir / "image.npy", mmap_mode="r")
        self.texts = [np.load(split_dir / text_features_file(name, text_encoder), mmap_mode="r") for name in captions]
        assert all(len(t) == len(self.image) for t in self.texts), "image and text arrays differ in length"
        self.rows = np.load(rows) if rows else np.arange(len(self.image))
        self.batch_size = batch_size
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, dtype=np.int64)  # shuffled rows not used yet in this epoch

    def __len__(self) -> int:
        return len(self.rows)

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Shuffled epochs instead of independent random draws: a pair that appeared twice in a batch would be
        its own wrong answer."""
        B = self.batch_size
        assert B <= len(self.rows), f"batch size {B} is larger than the {len(self.rows)} training pairs"
        if len(self.order) < B:
            self.order = self.rng.permutation(self.rows)  # new epoch; the few leftover rows are skipped
        batch, self.order = self.order[:B], self.order[B:]
        batch = np.sort(batch)  # disk order reads faster, and order inside a batch doesn't matter
        return self._to_device(self.image[batch]), self._to_device(self._pick_text(batch))

    def state_dict(self) -> dict:
        """Where the loader is: its random state and the rows left in this epoch. Saved in checkpoints."""
        return {"rng": self.rng.bit_generator.state, "order": self.order.copy()}

    def load_state_dict(self, state: dict):
        self.rng.bit_generator.state = state["rng"]
        self.order = state["order"]

    def _pick_text(self, batch: np.ndarray) -> np.ndarray:
        """One caption per image; with several caption sets, each image draws its own at random."""
        choice = self.rng.integers(len(self.texts), size=len(batch))
        text = np.empty((len(batch), self.texts[0].shape[1]), self.texts[0].dtype)
        for i, features in enumerate(self.texts):
            text[choice == i] = features[batch[choice == i]]
        return text

    def all_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Every pair at once, with its first caption set. For the small validation split."""
        return self._to_device(self.image[self.rows]), self._to_device(self.texts[0][self.rows])

    def _to_device(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x).to(self.device).float()  # stored as float16 to save space
