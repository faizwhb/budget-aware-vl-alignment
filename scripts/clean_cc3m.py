"""Result 3, Exp 3: clean CC3M with our own model, and draw a random control of the same size.

Usage:
    python scripts/clean_cc3m.py      # -> data/cc3m_features/train/rows_{clean,random}.npy, results/cleaning/stats.json

1. Repeated captions: keep one pair per caption (lower case; punctuation and spacing ignored), a random one.
   CC3M repeats "actor arrives at the premiere" over 5,000 times.
2. Near-duplicate photos: among what is left, drop a photo whose features (DINOv2-B CLS + patch mean, reduced to 256
   numbers with PCA) have cosine similarity above 0.95 with an earlier kept photo.
3. Filter: score every pair with our MLPs (image-caption cosine), using a model that never trained on it
   ("cross-fitting"): train on half A, score half B, and the other way round (two short runs, 3,000 steps, saved in
   out/cleaning/). Drop the lowest-scoring 20% of what is left.
Random control: the same number of pairs, drawn at random from all pairs. One seeded generator (seed 0) makes every
random choice, in this order: the copy kept per caption, the two halves, the control.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.training.checkpoint import load_checkpoint, model_from_checkpoint  # noqa: E402

DATA, OUT = ROOT / "data/cc3m_features/train", ROOT / "results/cleaning"
NEAR_DUPLICATE, DROP_WORST, SEED = 0.95, 0.20, 0


def caption_key(caption: str) -> str:
    """"Actor arrives at the premiere ." and "actor arrives at the premiere" count as the same caption"""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", caption.lower()).split())


@torch.no_grad()
def near_duplicates(image: np.ndarray, rows: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """For rows (in order): True for each photo that has a near-copy earlier in the list"""
    sample = np.sort(np.random.default_rng(SEED).choice(len(rows), min(100_000, len(rows)), replace=False))
    x = torch.from_numpy(image[rows[sample]]).cuda().float()
    mean = x.mean(0)
    _, _, directions = torch.linalg.svd(x - mean, full_matrices=False)  # PCA, fitted on a 100,000-photo sample
    del x
    z = torch.cat([F.normalize((torch.from_numpy(image[rows[a:a + 65536]]).cuda().float() - mean) @ directions[:256].T, dim=-1).half()
                   for a in range(0, len(rows), 65536)])  # (N, 256), projected in pieces to fit in memory
    duplicate = torch.zeros(len(z), dtype=torch.bool)
    for a in range(0, len(z), chunk):
        query = z[a:a + chunk]
        best = torch.full((len(query),), -1.0, device=z.device)
        query_rows = torch.arange(a, a + len(query), device=z.device)
        for b in range(0, a + len(query), 65536):  # each photo against every earlier photo, in blocks
            similarity = query @ z[b:min(b + 65536, a + len(query))].T
            columns = torch.arange(b, b + similarity.shape[1], device=z.device)
            similarity[columns[None, :] >= query_rows[:, None]] = -1  # only earlier photos, and not itself
            best = torch.maximum(best, similarity.max(1).values.float())
        duplicate[a:a + len(query)] = (best > NEAR_DUPLICATE).cpu()
    return duplicate.numpy()


def train_half(name: str, rows_file: Path) -> Path:
    """A short run on one half (skipped if it already exists)"""
    out = ROOT / "out/cleaning" / name
    if not (out / "best.pt").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--config", "mlp", f"train.rows={rows_file}",
                        "train.max_steps=3000", "optim.warmup_steps=300", f"train.out_dir={out}", "train.overwrite=true"],
                       check=True, cwd=ROOT)
    return out / "best.pt"


@torch.no_grad()
def score(checkpoint: Path, image: np.ndarray, text: np.ndarray, rows: np.ndarray, chunk: int = 65536) -> np.ndarray:
    """Cosine of each pair in the model's shared space"""
    model, scores = model_from_checkpoint(load_checkpoint(checkpoint, "cuda")).cuda().eval(), []
    for a in range(0, len(rows), chunk):
        r = rows[a:a + chunk]
        v = model.encode_image(torch.from_numpy(image[r]).cuda().float())
        t = model.encode_text(torch.from_numpy(text[r]).cuda().float())
        scores.append((v * t).sum(1).cpu())
    return torch.cat(scores).numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    image = np.load(DATA / "image.npy", mmap_mode="r")
    text = np.load(DATA / "text_original.npy", mmap_mode="r")
    captions = (DATA / "captions_original.txt").read_text().split("\n")[:-1]
    n, rng = len(captions), np.random.default_rng(SEED)

    groups = defaultdict(list)  # 1. one pair per caption
    for i in rng.permutation(n):
        groups[caption_key(captions[i])].append(i)
    keep = np.sort(np.array([g[0] for g in groups.values()]))
    after_captions = len(keep)

    keep = keep[~near_duplicates(image, keep)]  # 2. near-duplicate photos
    after_photos = len(keep)

    halves = rng.permutation(n) % 2 == 0  # 3. cross-fitted scores for every pair
    for name, part in (("A", halves), ("B", ~halves)):
        np.save(OUT / f"rows_half{name}.npy", np.flatnonzero(part))
    checkpoint = {name: train_half(f"half{name}", OUT / f"rows_half{name}.npy") for name in ("A", "B")}
    scores = np.empty(n, np.float32)
    scores[halves] = score(checkpoint["B"], image, text, np.flatnonzero(halves))  # half A scored by the model trained on B
    scores[~halves] = score(checkpoint["A"], image, text, np.flatnonzero(~halves))
    cut = np.quantile(scores[keep], DROP_WORST)
    clean = keep[scores[keep] > cut]
    random = np.sort(rng.choice(n, size=len(clean), replace=False))

    np.save(DATA / "rows_clean.npy", clean)
    np.save(DATA / "rows_random.npy", random)
    worst = np.argsort(scores)[:10]
    stats = {"pairs": n, "after removing repeated captions": after_captions, "after removing near-duplicate photos": after_photos,
             f"after dropping the worst {DROP_WORST:.0%}": len(clean), "kept share": len(clean) / n, "score cut": float(cut),
             "random control": len(random), "shared by cleaned and random": int(np.intersect1d(clean, random).size),
             "worst 10": [(captions[i], round(float(scores[i]), 3)) for i in worst]}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
