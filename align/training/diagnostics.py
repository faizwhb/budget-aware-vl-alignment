"""Numbers to watch while training, beyond the loss. Each one answers a question about what might be going wrong.

Logged every train.log_interval steps (cheap, from the current batch):
    grad_norm_*      How big is each part's gradient? Exploding or vanishing; one side doing all the learning.
    clipped          Was the gradient clipped this step? Clipping almost every step: the learning rate is too high.
    logit_match      Average logit for true pairs ...
    logit_mismatch   ... and for wrong pairs. Training should push these apart.
    batch_acc_*      Within the batch, is the true partner the best match? Easier to read than the loss.
    weight_norm_*    Size of each MLP's weights. Steady growth with no gain points to too little weight decay.

Logged every train.eval_interval steps (on all validation pairs):
    modality_gap     Distance between the average image and the average text embedding. 0 = the two clouds overlap.
    rank_*           How many of the D dimensions the embeddings really use (1 = all squeezed onto one line).
"""

import torch


def grad_norms(model) -> dict:
    """Gradient norm of each part, and of everything together. Call after backward(), before clipping."""
    parts = {"image": model.image_head.parameters(), "text": model.text_head.parameters(),
             "temperature": [model.log_t], "bias": [model.bias]}
    norms = {name: torch.sqrt(sum(p.grad.square().sum() for p in params)).item() for name, params in parts.items()}
    norms["total"] = sum(n ** 2 for n in norms.values()) ** 0.5  # same number clip_grad_norm_ uses
    return {f"grad_norm_{k}": v for k, v in norms.items()}


@torch.no_grad()
def batch_stats(logits: torch.Tensor) -> dict:
    """logits: (B, B) with the true pairs on the diagonal."""
    B = logits.size(0)
    match = logits.diagonal()
    right = torch.arange(B, device=logits.device)
    return {
        "logit_match": match.mean().item(),
        "logit_mismatch": ((logits.sum() - match.sum()) / (B * B - B)).item(),  # without copying the (B, B) matrix
        "batch_acc_i2t": (logits.argmax(dim=1) == right).float().mean().item(),  # each image picks a text
        "batch_acc_t2i": (logits.argmax(dim=0) == right).float().mean().item(),  # each text picks an image
    }


@torch.no_grad()
def weight_norms(model) -> dict:
    return {f"weight_norm_{side}": torch.sqrt(sum(p.square().sum() for n, p in head.named_parameters() if p.dim() == 2)).item()
            for side, head in (("image", model.image_head), ("text", model.text_head))}


def effective_rank(x: torch.Tensor) -> float:
    """exp(entropy) of the share of variance along each direction: d if spread evenly over d directions, 1 if on one."""
    s = torch.linalg.svdvals(x - x.mean(dim=0)).square()
    p = s / s.sum()
    return torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item()


@torch.no_grad()
def embedding_stats(image: torch.Tensor, text: torch.Tensor) -> dict:
    """image, text: (N, D) unit-length embeddings of the validation pairs."""
    return {
        "modality_gap": (image.mean(dim=0) - text.mean(dim=0)).norm().item(),
        "cos_match": (image * text).sum(dim=1).mean().item(),  # true pairs
        "cos_mismatch": (image @ text.mean(dim=0)).mean().item(),  # each image against the average text: mostly wrong pairs
        "rank_image": effective_rank(image.float()),
        "rank_text": effective_rank(text.float()),
    }
