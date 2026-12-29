"""Experiment configuration.

One YAML file per experiment (see configs/), with three sections that map to the dataclasses below:
    model: AlignConfig   shape of the trained heads
    optim: OptimConfig   optimizer and learning-rate schedule
    train: TrainConfig   data, batch size, run length, logging

Any value can be overridden on the command line as section.key=value, e.g.
    python scripts/train.py --config mlp optim.lr=3e-4 train.seed=1 train.out_dir=out/mlp_seed1
"""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from align.model.config import AlignConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@dataclass
class OptimConfig:
    lr: float = 1e-3  # peak learning rate (reached at the end of warmup)
    min_lr: float = 0.0  # learning rate at the end of the cosine decay
    warmup_steps: int = 500  # linear warmup from ~0 to lr
    weight_decay: float = 1e-4  # on weight matrices only
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0  # max gradient norm


@dataclass
class TrainConfig:
    data_dir: str = "data/cc3m_features"  # written by scripts/prepare_data.py
    out_dir: str = "out/mlp"
    init_from: str = "scratch"  # "scratch" or "resume" (continue from out_dir/ckpt.pt)
    overwrite: bool = False  # allow a scratch run to replace an existing run in out_dir
    captions: str = "original"  # caption sets joined by "+"; with several, each image draws one at random per step
    text_encoder: str = "embeddinggemma"  # whose caption features to read: a key of align.encoders.TEXT_ENCODERS
    rows: str = ""  # optional .npy file of row numbers: train on this subset only
    batch_size: int = 4096  # every other text in the batch is a wrong answer, so bigger = harder and better
    max_steps: int = 10000
    log_interval: int = 50  # write training diagnostics (grad norms, logits, ...) to train.csv
    eval_interval: int = 500  # validate, write val.csv, keep best.pt, save ckpt.pt
    seed: int = 0
    device: str = "cuda"

    def __post_init__(self):
        assert self.init_from in ("scratch", "resume"), 'train.init_from must be "scratch" or "resume"'
        assert self.batch_size >= 2, "train.batch_size must be at least 2: the loss needs wrong pairs to compare with"
        from align.encoders import TEXT_ENCODERS  # here, not at the top: the encoders import heavy libraries
        assert self.text_encoder in TEXT_ENCODERS, f"train.text_encoder must be one of {sorted(TEXT_ENCODERS)}"


@dataclass
class Config:
    model: AlignConfig = field(default_factory=AlignConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


SECTIONS = {"model": AlignConfig, "optim": OptimConfig, "train": TrainConfig}


def _coerce(value, default, where: str):
    """Convert a YAML / command-line value to the type of the field's default."""
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{where}: expected true/false, got {value!r}")
        return value
    try:
        if isinstance(default, int):
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            return int(value)
        if isinstance(default, float):
            return float(value)  # also handles "1e-3", which YAML reads as a string
    except ValueError:
        raise ValueError(f"{where}: expected {type(default).__name__}, got {value!r}") from None
    return str(value)


def _build(cls, values: dict, section: str):
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown {section} option(s) {sorted(unknown)}; valid: {sorted(known)}")
    defaults = cls()
    return cls(**{k: _coerce(v, getattr(defaults, k), f"{section}.{k}") for k, v in values.items()})


def resolve_config_path(name_or_path: str) -> Path:
    """'mlp' -> configs/mlp.yaml; a path is used as-is."""
    for path in (Path(name_or_path), CONFIG_DIR / f"{name_or_path}.yaml"):
        if path.is_file():
            return path
    available = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
    raise FileNotFoundError(f"no config {name_or_path!r}; available in configs/: {available}")


def load_config(name_or_path: str | None = None, overrides: list[str] = ()) -> Config:
    """Load a YAML config, apply section.key=value overrides, and validate everything."""
    raw = {}
    if name_or_path:
        with open(resolve_config_path(name_or_path)) as f:
            raw = yaml.safe_load(f) or {}

    for item in overrides:
        key, sep, value = item.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot:
            raise ValueError(f"override {item!r} must look like section.key=value, e.g. optim.lr=3e-4")
        raw.setdefault(section, {})[name] = yaml.safe_load(value)  # "8" -> 8, "true" -> True, "mlp" -> "mlp"

    unknown = set(raw) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown config section(s) {sorted(unknown)}; valid: {list(SECTIONS)}")
    return Config(**{s: _build(cls, raw.get(s) or {}, s) for s, cls in SECTIONS.items()})


def config_to_dict(cfg: Config) -> dict:
    return asdict(cfg)


def save_config(cfg: Config, path: Path):
    with open(path, "w") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)
