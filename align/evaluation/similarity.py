"""How similar are two representations of the same items, whatever their coordinates?

Both measures compare item i in space A with item i in space B, so they work even when the spaces have different
sizes or unrelated axes, as two unaligned encoders do.
    mutual kNN@k  for each item, the share of its k nearest neighbours (by cosine) that are the same in both spaces;
                  averaged over items. Chance is about k / n.
    linear CKA    centred kernel alignment (Kornblith et al., 2019): 1 if one space is a rotation and scaling of the
                  other, near 0 if unrelated.
"""

import torch
import torch.nn.functional as F


def mutual_knn(a: torch.Tensor, b: torch.Tensor, k: int = 10) -> float:
    """a (n, d1), b (n, d2), row i of each describes the same item"""
    def neighbours(x):
        x = F.normalize(x, dim=-1)
        similarity = x @ x.T
        similarity.fill_diagonal_(-1e8)  # an item is not its own neighbour
        return torch.zeros_like(similarity).scatter_(1, similarity.topk(k, dim=1).indices, 1)  # (n, n) 0/1
    return ((neighbours(a) * neighbours(b)).sum(dim=1) / k).mean().item()


def cka(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a - a.mean(dim=0), b - b.mean(dim=0)
    return ((a.T @ b).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm())).item()
