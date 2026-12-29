"""Linear probes: how much a classifier can read off a set of features with one linear layer.

The probe is L2-regularised logistic regression, fitted on all training rows at once with L-BFGS. The problem is
convex, so there is no seed and no learning rate. The L2 penalty is chosen on a holdout taken from the training
rows, never on test data.
"""

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

L2_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


def fit_linear(x: torch.Tensor, y: torch.Tensor, l2: float, multi_label: bool = False):
    """x (N, D); y (N,) class ids, or (N, C) 0/1 if multi_label. Returns predict: (M, D) -> (M, C) logits."""
    n_classes = y.shape[1] if multi_label else int(y.max()) + 1
    W = torch.zeros(x.shape[1], n_classes, device=x.device, requires_grad=True)
    b = torch.zeros(n_classes, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([W, b], max_iter=300, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = x @ W + b
        loss = F.binary_cross_entropy_with_logits(logits, y) if multi_label else F.cross_entropy(logits, y)
        loss = loss + l2 * W.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return lambda q: (q @ W + b).detach()


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == y).float().mean().item()


def mean_average_precision(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Multi-label: average precision of each class's ranking, averaged over classes."""
    return average_precision_score(y.cpu().numpy(), logits.cpu().numpy(), average="macro")


def linear_probe(x: torch.Tensor, y: torch.Tensor, multi_label: bool = False, group: int = 1, l2_grid=L2_GRID):
    """Choose L2 on the last 20% of the training rows, then refit on all of them. Returns predict (logits).

    group: rows that belong together (the 5 captions of one photo) never straddle the holdout split.
    The features are divided by one global scale first, which keeps their geometry and makes one L2 grid fit all."""
    scale = x.std()
    x = x / scale
    cut = int(len(x) // group * 0.8) * group
    score = mean_average_precision if multi_label else accuracy
    held_out = [score(fit_linear(x[:cut], y[:cut], l2, multi_label)(x[cut:]), y[cut:]) for l2 in l2_grid]
    best = l2_grid[max(range(len(l2_grid)), key=held_out.__getitem__)]
    predict = fit_linear(x, y, best, multi_label)
    return lambda q: predict(q / scale)
