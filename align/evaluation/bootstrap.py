"""95% confidence intervals by bootstrap: resample the test items with replacement, recompute, take the middle 95%.

COCO's 5 captions of one photo are not independent tests, so they are resampled together: a cluster bootstrap over
photos. Paired differences (a changed caption against the unchanged one, the same photo) resample the pair together,
so the interval is for the difference itself.
"""

import torch


def bootstrap_ci(values: torch.Tensor, groups: torch.Tensor | None = None, n_resamples: int = 2000, seed: int = 0) -> list[float]:
    """values: (N,) per-item numbers (1/0 for hit/miss, or a paired difference). groups: (N,) cluster id per item
    (e.g. the photo a caption belongs to), resampled together. Returns [low, high] of the mean, in the units of values."""
    values = values.double().cpu()
    g = torch.Generator().manual_seed(seed)
    if groups is None:
        draws = torch.randint(len(values), (n_resamples, len(values)), generator=g)
        means = values[draws].mean(dim=1)
    else:
        groups = groups.cpu()
        ids, cluster = torch.unique(groups, return_inverse=True)
        sums = torch.zeros(len(ids), dtype=torch.double).index_add_(0, cluster, values)  # per cluster
        counts = torch.bincount(cluster, minlength=len(ids)).double()
        draws = torch.randint(len(ids), (n_resamples, len(ids)), generator=g)
        means = sums[draws].sum(dim=1) / counts[draws].sum(dim=1)
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    return [low, high]


def percent_ci(hits: torch.Tensor, groups: torch.Tensor | None = None, decimals: int = 2, **kwargs) -> list[float]:
    """hits: (N,) bool -> [low, high] in percent"""
    return [round(100 * x, decimals) for x in bootstrap_ci(hits.float(), groups, **kwargs)]
