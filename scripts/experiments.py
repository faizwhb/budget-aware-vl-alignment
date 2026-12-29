"""Result 3: every training run, as the exact scripts/train.py command it was trained with.

Usage:
    python scripts/experiments.py list                 # print every command
    python scripts/experiments.py run e2_both          # train one experiment, all its seeds
    python scripts/experiments.py run e2_both --seeds 2
    python scripts/experiments.py run e3_cleaned --seeds 1 2   # the extra seeds of Exp 3

All runs start from configs/mlp.yaml and change only what is listed below. Before training:
    python scripts/cache_cc3m.py                                 # DINOv2-B features of every CC3M photo
    python scripts/dreamlip_captions.py                          # DreamLIP's captions, for Exp 2
    python scripts/prepare_data.py --captions original ib        # pack the features, encode the captions
    python scripts/prepare_data.py --text_encoder gte-large      # for t_gte (qwen3-embedding for t_qwen3emb, qwen3-0.6b for t_qwen3)
    python scripts/clean_cc3m.py                                 # for e3_cleaned and e3_random_control
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN = "data/cc3m_features/train"
WITH_IB = f"train.rows={TRAIN}/rows_ib.npy"  # Exp 2: only the photos that have an InstructBLIP caption

EXPERIMENTS = {  # name -> (seeds, overrides of configs/mlp.yaml)
    # Exp 1: all of CC3M, original captions
    "e1_baseline": ([0, 1, 2], []),
    # Exp 2: which captions? The same 2,823,019 photos in all three
    "e2_original": ([0, 1, 2], [WITH_IB]),
    "e2_instructblip": ([0, 1, 2], [WITH_IB, "train.captions=ib"]),
    "e2_both": ([0, 1, 2], [WITH_IB, "train.captions=original+ib"]),  # each photo draws one of its two captions per batch
    # Exp 3: what else matters? One setting changed at a time
    "e3_batch1024": ([0], ["train.batch_size=1024"]),
    "e3_batch16384": ([0], ["train.batch_size=16384"]),
    "e3_steps3000": ([0], ["train.max_steps=3000", "optim.warmup_steps=300"]),
    "e3_embed256": ([0], ["model.embed_dim=256"]),
    "e3_embed1024": ([0], ["model.embed_dim=1024"]),
    "e3_cleaned": ([0], [f"train.rows={TRAIN}/rows_clean.npy"]),  # from scripts/clean_cc3m.py
    "e3_random_control": ([0], [f"train.rows={TRAIN}/rows_random.npy"]),  # the same number of pairs, drawn at random
    # Cleaning and model-written captions together: the cleaned (or random) pairs that have an InstructBLIP caption,
    # trained on original + InstructBLIP as in e2_both
    "e3_cleaned_both": ([0, 1, 2], [f"train.rows={TRAIN}/rows_clean_ib.npy", "train.captions=original+ib"]),
    "e3_random_both": ([0, 1, 2], [f"train.rows={TRAIN}/rows_random_ib.npy", "train.captions=original+ib"]),
    # Which text encoder? The Exp 1 recipe with another frozen text side (scripts/prepare_data.py --text_encoder ...)
    "t_gte": ([0, 1, 2], ["train.text_encoder=gte-large", "model.text_dim=1024"]),  # SAIL's text encoder
    "t_qwen3": ([0, 1, 2], ["train.text_encoder=qwen3-0.6b", "model.text_dim=1024"]),  # a plain language model (kept, not in the main results)
    "t_qwen3emb": ([0, 1, 2], ["train.text_encoder=qwen3-embedding", "model.text_dim=1024"]),  # the same model trained to embed sentences
    # Budget curves: less data, or a narrower / wider layer (Exp 1 recipe otherwise)
    "b_data10": ([0], [f"train.rows={TRAIN}/rows_fraction10.npy"]),
    "b_data25": ([0], [f"train.rows={TRAIN}/rows_fraction25.npy"]),
    "b_data50": ([0], [f"train.rows={TRAIN}/rows_fraction50.npy"]),
    "b_width512": ([0], ["model.hidden_dim=512"]),
    "b_width1024": ([0], ["model.hidden_dim=1024"]),
    "b_width8192": ([0], ["model.hidden_dim=8192"]),
    "b_width32768": ([0], ["model.hidden_dim=32768"]),  # 109,123,074 trained numbers: the size of SAIL's layer (109,109,250)
}
EXTRA_SEEDS = {name: [1, 2] for name in EXPERIMENTS if name.startswith("e3_") and EXPERIMENTS[name][0] == [0]}  # confidence for Exp 3's single runs
FRACTIONS = (10, 25, 50)


def overrides(name: str, seed: int) -> list[str]:
    return [f"train.seed={seed}", f"train.out_dir=out/{name}/seed{seed}", *EXPERIMENTS[name][1]]


def rows_fraction(percent: int):
    """rows_fraction<p>.npy: a random p% of the training rows. Nested: the 10% are inside the 25%, inside the 50%."""
    path = ROOT / TRAIN / f"rows_fraction{percent}.npy"
    if not path.exists():
        n = len(np.load(ROOT / TRAIN / "image.npy", mmap_mode="r"))
        order = np.random.default_rng(0).permutation(n)
        np.save(path, np.sort(order[:round(n * percent / 100)]))


def rows_both(subset: str):
    """rows_<subset>_ib.npy: the rows of rows_<subset>.npy that also have an InstructBLIP caption"""
    path = ROOT / TRAIN / f"rows_{subset}_ib.npy"
    if not path.exists():
        rows_with_caption("ib")
        np.save(path, np.intersect1d(np.load(ROOT / TRAIN / f"rows_{subset}.npy"), np.load(ROOT / TRAIN / "rows_ib.npy")))


def rows_with_caption(name: str):
    """rows_<name>.npy: the training rows that have a caption from that set (an empty line means none)"""
    path = ROOT / TRAIN / f"rows_{name}.npy"
    if not path.exists():
        has = np.array([bool(line) for line in (ROOT / TRAIN / f"captions_{name}.txt").read_text().split("\n")[:-1]])
        np.save(path, np.flatnonzero(has))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["list", "run"])
    parser.add_argument("name", nargs="?", choices=EXPERIMENTS)
    parser.add_argument("--seeds", type=int, nargs="*")
    args = parser.parse_args()
    if args.action == "list":
        for name, (seeds, _) in EXPERIMENTS.items():
            for seed in seeds + EXTRA_SEEDS.get(name, []):
                print("python scripts/train.py --config mlp", " ".join(overrides(name, seed)))
        return
    if args.name is None:
        parser.error("run needs an experiment name")
    if WITH_IB in EXPERIMENTS[args.name][1]:
        rows_with_caption("ib")
    for percent in FRACTIONS:
        rows_fraction(percent)
    for subset in ("clean", "random"):
        rows_both(subset)
    for seed in args.seeds if args.seeds is not None else EXPERIMENTS[args.name][0]:
        subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--config", "mlp", *overrides(args.name, seed)], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
