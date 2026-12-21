"""Evaluation metrics.

Recall@K: search with one side of a pair; how often is its true partner among the first K results?
It depends on how many items are searched (more items, more competition), so always report that number too.
"""

import torch

from align.training.diagnostics import embedding_stats
from align.training.loss import siglip_loss


@torch.no_grad()
def recall_at_k(queries: torch.Tensor, items: torch.Tensor, ks=(1, 5, 10), chunk: int = 2048) -> dict:
    """queries[i] and items[i] are a true pair. Both (N, D) and unit length. Returns {"R@1": ..., ...}."""
    ranks = []
    for start in range(0, len(queries), chunk):  # in chunks, so the similarity matrix never fills the GPU
        q = queries[start:start + chunk]
        similarity = q @ items.T  # (chunk, N)
        partner = torch.arange(start, start + len(q), device=q.device)
        true_similarity = similarity.gather(1, partner[:, None])  # (chunk, 1)
        ranks.append((similarity > true_similarity).sum(dim=1))  # how many items beat the true partner; 0 = found first
    ranks = torch.cat(ranks)
    return {f"R@{k}": (ranks < k).float().mean().item() for k in ks}


@torch.no_grad()
def evaluate(model, image_features: torch.Tensor, text_features: torch.Tensor, batch_size: int) -> dict:
    """Validation loss, and recall in both search directions over all validation pairs."""
    model.eval()
    image, text = model.encode_image(image_features), model.encode_text(text_features)  # (N, D) each

    # The loss depends on the batch size (more wrong pairs per image), so use the training one where possible
    B = min(batch_size, len(image))
    losses = []
    for start in range(0, len(image) - B + 1, B):
        similarity = image[start:start + B] @ text[start:start + B].T
        losses.append(siglip_loss(model.log_t.exp() * similarity + model.bias).item())
    model.train()

    metrics = {"loss": sum(losses) / len(losses)}
    metrics |= {f"i2t_{k}": v for k, v in recall_at_k(image, text).items()}  # image -> text
    metrics |= {f"t2i_{k}": v for k, v in recall_at_k(text, image).items()}  # text -> image
    metrics |= embedding_stats(image, text)
    return metrics
