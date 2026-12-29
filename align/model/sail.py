"""SAIL's alignment layer (Zhang, Yang & Agrawal, "Assessing and Learning Alignment of Unimodal Vision and Language
Models", CVPR 2025, arXiv 2412.04616; code: github.com/lezhang7/SAIL).

Rewritten from their code so that their released weights (sail_dinov2l_gte.pt) load with strict=True:
the module names below are theirs. One layer per side, on top of frozen encoders:

    photo   -> DINOv2-L  (frozen) -> CLS + patch mean (2048,) -> LayerNorm -> StarMLP -> (1024,)
    caption -> GTE-large (frozen) -> first token      (1024,) -> LayerNorm -> StarMLP -> (1024,)

109,109,250 trained numbers in all: 83,923,968 on the photo side, 25,185,280 on the text side, plus scale and bias.
"""

import codecs
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAIL_WEIGHTS = Path(__file__).resolve().parents[2] / "models/sail_dinov2l_gte.pt"  # huggingface.co/le723z/sail (gated)


class StarMLP(nn.Module):
    """Two parallel projections to 8x the width, multiplied element by element, then one projection down.
    The product lets the layer represent interactions between input dimensions with a single hidden layer."""

    def __init__(self, dim: int, out_dim: int, width: int = 8):
        super().__init__()
        self.f1 = nn.Linear(dim, width * dim)
        self.f2 = nn.Linear(dim, width * dim)
        self.g = nn.Linear(width * dim, out_dim)

    def forward(self, x):
        a, b = self.f1(x).clamp(-1e3, 1e3), self.f2(x).clamp(-1e3, 1e3)  # SAIL clamps both, against overflow
        return self.g(F.relu6(a) * b)


class SAILLayer(nn.Module):
    def __init__(self, image_dim: int = 2048, text_dim: int = 1024, embed_dim: int = 1024):
        super().__init__()
        self.vision_mapping_network = StarMLP(image_dim, embed_dim)
        self.vision_layer_norm = nn.LayerNorm(image_dim)
        self.text_mapping_network = StarMLP(text_dim, embed_dim)
        self.text_layer_norm = nn.LayerNorm(text_dim)
        self.logit_scale = nn.Parameter(torch.zeros(1))  # learned: e^3.1636 = 23.66 in the released weights
        self.logit_bias = nn.Parameter(torch.zeros(1))  # learned: -10.17
        for m in self.modules():  # SAIL's initialisation
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 2048) DINOv2-L features -> unit-length (N, 1024)"""
        return F.normalize(self.vision_mapping_network(self.vision_layer_norm(x)), dim=-1)

    def encode_text(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 1024) GTE features -> unit-length (N, 1024)"""
        return F.normalize(self.text_mapping_network(self.text_layer_norm(x)), dim=-1)


def load_sail(path: Path = SAIL_WEIGHTS) -> SAILLayer:
    """The released, trained layer."""
    # The checkpoint also stores a few numpy values; allow only those, keeping torch's safe loader on
    allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType, codecs.encode]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module.").removeprefix("vlhead."): v for k, v in state.get("state_dict", state).items()}
    layer = SAILLayer()
    layer.load_state_dict(state, strict=True)
    return layer.eval()
