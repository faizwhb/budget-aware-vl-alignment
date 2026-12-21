"""Shape of the trained part. The two encoders are frozen, so they have no settings here."""

from dataclasses import dataclass


@dataclass
class AlignConfig:
    image_dim: int = 1536  # DINOv2-B: CLS token (768) + average of the patch tokens (768)
    text_dim: int = 768  # EmbeddingGemma
    hidden_dim: int = 2048  # width of each MLP's hidden layer
    embed_dim: int = 512  # size D of the shared space both sides are mapped into
    init_temperature: float = 10.0  # SigLIP's starting value for t
    init_bias: float = -10.0  # SigLIP's starting value for b (see matching_bias in align/training/loss.py)

    def __post_init__(self):
        assert self.init_temperature > 0, "init_temperature must be positive"
