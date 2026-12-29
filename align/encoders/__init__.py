"""The frozen encoders. Preparing data and inference both use these, so features always match."""

from align.encoders import image, text
from align.encoders.image import ImageEncoder
from align.encoders.text import GTEEncoder, TextEncoder

# Saved in every checkpoint: the heads only make sense on top of the towers they were trained with
TOWERS = {"image": image.NAME, "text": text.NAME}

__all__ = ["ImageEncoder", "TextEncoder", "GTEEncoder", "TOWERS"]
