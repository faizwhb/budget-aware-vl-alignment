"""Saving and loading checkpoints.

A run keeps two files in train.out_dir:
    best.pt    the step with the best validation recall: use this one for evaluation and inference
    ckpt.pt    the latest step, with everything needed to resume training exactly where it stopped

Each is a dict with:
    model           model state_dict (the two MLPs, temperature and bias; the frozen towers are not included)
    model_config    asdict(AlignConfig), enough to rebuild the model for inference
    towers          names of the frozen encoders the heads were trained on (the text one is train.text_encoder)
    config          the full experiment config
    step            last completed training step
    metrics         validation metrics at that step
  ckpt.pt only:
    optimizer       optimizer state_dict
    loader          the data loader's random state and the rest of its current epoch
    best_recall     best validation recall so far
    torch_rng       torch's random state
"""

import os
from dataclasses import asdict
from pathlib import Path

import torch

from align.config import Config, config_to_dict
from align.encoders import text_encoder_for, towers
from align.model import AlignConfig, AlignModel


def save_checkpoint(path: Path, model: AlignModel, step: int, metrics: dict, cfg: Config, **resume_state):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "model_config": asdict(cfg.model),
        "towers": towers(cfg.train.text_encoder),
        "config": config_to_dict(cfg),
        "step": step,
        "metrics": metrics,
        **resume_state,
    }, tmp)
    os.replace(tmp, path)  # atomic: readers never see a half-written checkpoint


def load_checkpoint(path: Path, device: str = "cpu") -> dict:
    # weights_only=False: the loader's random state is a plain dict of Python ints, which the safe loader refuses.
    # Only load checkpoints you made yourself.
    return torch.load(path, map_location=device, weights_only=False)


def model_from_checkpoint(ckpt: dict) -> AlignModel:
    """Rebuild the model described by ckpt["model_config"] and load its weights."""
    text_encoder_for(ckpt.get("towers", towers()))  # raises if the heads were trained on towers this code doesn't know
    model = AlignModel(AlignConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model
