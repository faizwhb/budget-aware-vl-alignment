"""The whole trained model: one head per side, plus a temperature and a bias for the loss.

    image features (B, 1536) -> image head -> (B, D) \
                                                      similarity of every image with every text (B, B)
    text features  (B, 768)  -> text head  -> (B, D) /
"""

import math

import torch
import torch.nn as nn

from align.model.config import AlignConfig
from align.model.head import Head


class AlignModel(nn.Module):
    def __init__(self, config: AlignConfig):
        super().__init__()
        self.config = config
        self.image_head = Head(config.image_dim, config)
        self.text_head = Head(config.text_dim, config)
        # Cosine similarities only span -1 to 1, too narrow for confident yes/no answers.
        # The temperature t stretches them and the bias b shifts them. Both are learned.
        self.log_t = nn.Parameter(torch.tensor(math.log(config.init_temperature)))  # learning log(t) keeps t positive
        self.bias = nn.Parameter(torch.tensor(config.init_bias))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_image(self, features: torch.Tensor) -> torch.Tensor:
        return self.image_head(features)

    def encode_text(self, features: torch.Tensor) -> torch.Tensor:
        return self.text_head(features)

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """(B, image_dim), (B, text_dim) -> logits (B, B), where logits[i, j] compares image i with text j."""
        image = self.encode_image(image_features)  # (B, D)
        text = self.encode_text(text_features)  # (B, D)
        similarity = image @ text.T  # (B, B)
        return self.log_t.exp() * similarity + self.bias
