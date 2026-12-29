"""The frozen encoders. Preparing data, training, inference and evaluation all use these, so features always match."""

from align.encoders import image
from align.encoders.image import ImageEncoder
from align.encoders.text import GTEEncoder, LMEncoder, QwenEmbeddingEncoder, TextEncoder

TEXT_ENCODERS = {"embeddinggemma": TextEncoder, "gte-large": GTEEncoder, "qwen3-0.6b": LMEncoder,
                 "qwen3-embedding": QwenEmbeddingEncoder}
DEFAULT_TEXT_ENCODER = "embeddinggemma"


def towers(text_encoder: str = DEFAULT_TEXT_ENCODER) -> dict:
    """Saved in every checkpoint: the heads only make sense on top of the towers they were trained with"""
    return {"image": image.NAME, "text": TEXT_ENCODERS[text_encoder].NAME}


def text_encoder_for(checkpoint_towers: dict) -> str:
    """The registry name of the text encoder a checkpoint was trained on"""
    by_name = {cls.NAME: key for key, cls in TEXT_ENCODERS.items()}
    if checkpoint_towers.get("image") != image.NAME or checkpoint_towers.get("text") not in by_name:
        raise ValueError(f"unknown towers {checkpoint_towers}; known: image {image.NAME}, text {sorted(by_name)}")
    return by_name[checkpoint_towers["text"]]


def text_features_file(captions: str, text_encoder: str = DEFAULT_TEXT_ENCODER) -> str:
    """text_original.npy for the default encoder, text_original.gte-large.npy for another"""
    return f"text_{captions}.npy" if text_encoder == DEFAULT_TEXT_ENCODER else f"text_{captions}.{text_encoder}.npy"


TOWERS = towers()

__all__ = ["ImageEncoder", "TextEncoder", "GTEEncoder", "LMEncoder", "QwenEmbeddingEncoder", "TEXT_ENCODERS", "towers", "text_encoder_for",
           "text_features_file", "TOWERS"]
