"""Search in both directions on COCO, where every photo has 5 captions (caption j belongs to photo j // 5).

A rank counts the wrong items that score AT LEAST as high as the right one, so ties count as misses. COCO repeats
some captions word for word under different photos (136 strings in Karpathy test); identical captions get identical
scores, and without this rule the result would depend on how a sort happens to order equal numbers.

R@K = share of queries whose right answer has rank < K (rank 0 = found first), in percent.
"""

import numpy as np
import torch
from scipy.stats import hypergeom

from align.data.coco import CAPTIONS_PER_PHOTO as G
from align.evaluation.bootstrap import percent_ci


def owner(n_captions: int, device=None) -> torch.Tensor:
    """(captions,) the photo each caption belongs to"""
    return torch.arange(n_captions, device=device) // G


def photo_to_caption_ranks(similarity: torch.Tensor) -> torch.Tensor:
    """similarity (photos, captions) -> (photos,) captions of OTHER photos scoring >= the photo's best own caption"""
    n_photos, n_captions = similarity.shape
    mine = owner(n_captions, similarity.device)[None] == torch.arange(n_photos, device=similarity.device)[:, None]
    best_own = similarity.masked_fill(~mine, -torch.inf).amax(dim=1, keepdim=True)  # (photos, 1)
    return ((similarity >= best_own) & ~mine).sum(dim=1)


def caption_to_photo_ranks(similarity: torch.Tensor) -> torch.Tensor:
    """similarity (photos, captions) -> (captions,) OTHER photos scoring >= the caption's own photo"""
    own_score = similarity.gather(0, owner(similarity.shape[1], similarity.device)[None])  # (1, captions)
    return (similarity >= own_score).sum(dim=0) - 1  # minus the own photo itself


def recall(ranks: torch.Tensor, ks=(1, 5, 10)) -> dict[str, float]:
    """In percent. Hits / queries is exact at 3 decimals for 5,000 or 25,000 queries."""
    return {f"R@{k}": round(100 * (ranks < k).sum().item() / len(ranks), 3) for k in ks}


def coco_recall(image: torch.Tensor, text: torch.Tensor, ks=(1, 5, 10)) -> dict[str, float]:
    """image (photos, D), text (5 * photos, D), both unit length -> {"photo -> caption R@1": ..., ...}"""
    similarity = image @ text.T
    return ({f"photo -> caption {k}": v for k, v in recall(photo_to_caption_ranks(similarity), ks).items()}
            | {f"caption -> photo {k}": v for k, v in recall(caption_to_photo_ranks(similarity), ks).items()})


def coco_recall_ci(image: torch.Tensor, text: torch.Tensor, ks=(1, 5, 10)) -> dict[str, list[float]]:
    """95% bootstrap intervals of coco_recall's numbers, resampling photos (with their 5 captions)"""
    similarity = image @ text.T
    p2c, c2p = photo_to_caption_ranks(similarity), caption_to_photo_ranks(similarity)
    photos, caption_photo = torch.arange(len(image)), owner(len(text))
    return ({f"photo -> caption R@{k} 95% CI": percent_ci(p2c.cpu() < k, photos) for k in ks}
            | {f"caption -> photo R@{k} 95% CI": percent_ci(c2p.cpu() < k, caption_photo) for k in ks})


def recall_by_collection_size(ranks: torch.Tensor, n_photos: int, sizes: list[int], k: int) -> list[float]:
    """R@k (percent) if each caption were searched among only `size` photos: its own photo + size - 1 others drawn
    at random from the other n_photos - 1. Exact average over all such collections, no sampling.

    A caption with `rank` photos beating its own is still a hit if at most k - 1 of them are drawn. The number drawn
    follows a hypergeometric distribution (size - 1 draws, without replacement, from n_photos - 1 photos of which
    `rank` beat the own photo)."""
    better = ranks.cpu().numpy()
    return [round(100 * float(hypergeom.cdf(k - 1, n_photos - 1, better, size - 1).mean()), 4) for size in sizes]
