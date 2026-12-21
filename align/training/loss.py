"""SigLIP's sigmoid loss (https://arxiv.org/abs/2303.15343)."""

import math

import torch
import torch.nn.functional as F


def siglip_loss(logits: torch.Tensor) -> torch.Tensor:
    """Ask one yes/no question per image-text pair: "do these two belong together?"

    logits: (B, B), where row i is image i, column j is text j, and the true pairs lie on the diagonal.

    For B = 3 the right answers are        +1 -1 -1
                                           -1 +1 -1
                                           -1 -1 +1
    sigmoid(answer * logit) is the probability the model gives to the right answer, and the loss is its
    negative log. We add up all B * B questions and divide by B, so it reads as "loss per image".
    """
    B = logits.size(0)
    answers = 2 * torch.eye(B, device=logits.device) - 1  # +1 on the diagonal, -1 everywhere else
    return -F.logsigmoid(answers * logits).sum() / B


def matching_bias(batch_size: int) -> float:
    """Why the bias b starts far below 0.

    Each image has 1 matching text and B - 1 wrong ones, so before learning anything the best guess for
    any pair is "yes" with odds of 1 to B - 1. The logit of those odds is -log(B - 1): -8.3 for B = 4096.
    We start at SigLIP's -10 (model.init_bias), close to this, and let training adjust it.
    """
    return -math.log(batch_size - 1)
