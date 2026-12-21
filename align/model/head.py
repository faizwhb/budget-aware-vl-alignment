"""The MLP that maps one encoder's features into the shared space."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from align.model.config import AlignConfig


class Head(nn.Module):
    """features (B, in_dim) -> unit-length embeddings (B, D)"""

    def __init__(self, in_dim: int, config: AlignConfig):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)  # the two encoders produce numbers on very different scales; this evens them out
        self.fc = nn.Linear(in_dim, config.hidden_dim)
        self.act = nn.GELU()  # without it, the two linear layers would collapse into one
        self.proj = nn.Linear(config.hidden_dim, config.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.act(self.fc(self.norm(x))))
        return F.normalize(x, dim=-1)  # unit length: a dot product of two embeddings is now their cosine similarity
