"""Train the alignment heads from a YAML config.

Usage:
    python scripts/train.py --config mlp                          # configs/mlp.yaml
    python scripts/train.py --config mlp train.seed=1 train.out_dir=out/mlp_seed1
    python scripts/train.py --config mlp train.captions=original+ib+sv+lla train.out_dir=out/mlp_dreamlip
    python scripts/train.py --config mlp train.init_from=resume   # continue from out_dir/ckpt.pt
    python scripts/train.py --config mlp --dry_run                # print the resolved config and model size, then exit

Overrides are section.key=value for the sections model / optim / train (see configs/mlp.yaml for every option).
The training loop itself is in align/training/trainer.py.
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from align.config import config_to_dict, load_config  # noqa: E402
from align.model import AlignModel  # noqa: E402
from align.training.trainer import TrainingError, train  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="mlp", help="config name in configs/ (e.g. mlp) or a path to a YAML file")
    parser.add_argument("--dry_run", action="store_true", help="print the resolved config and model size, then exit")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. optim.lr=3e-4 train.seed=1")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    if args.dry_run:
        print(f"model: {AlignModel(cfg.model).num_params() / 1e6:.2f}M params")
        return

    try:
        train(cfg)
    except TrainingError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
