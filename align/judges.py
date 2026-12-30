"""Judges: models that score how well an image fits a text, all behind one interface.

    judge.embed_images(images) -> (N, D) unit length      images: PIL images
    judge.embed_texts(texts)   -> (N, D) unit length
    score = cosine similarity, comparable within one judge only (each has its own scale)

    ours      DINOv2-B + EmbeddingGemma (frozen) + our trained MLPs     (a checkpoint from scripts/train.py)
    no layer  DINOv2-B's CLS token against EmbeddingGemma, both 768-d   (what our towers do before any training)
    sail      DINOv2-L + GTE-large (frozen) + SAIL's trained layer
    clip      CLIP ViT-B/32, the model CLIPScore uses
    siglip    SigLIP B/16, both encoders trained together, about our size

Identical texts always get identical embeddings: each distinct string is encoded once. Without this, float16 noise
from batching (padding) can make two copies of the same caption differ, and a tie would be decided by noise.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from align.encoders import TEXT_ENCODERS, GTEEncoder, ImageEncoder, TextEncoder, text_encoder_for, towers
from align.encoders.text import PROMPT
from align.model.sail import load_sail
from align.training.checkpoint import load_checkpoint, model_from_checkpoint

CLIP_REPO = "openai/clip-vit-base-patch32"
SIGLIP_REPO = "google/siglip-base-patch16-224"
# The one model of ours that Results 5 and 6 (and the negation test) use, fixed so they stay comparable while more
# runs train: the best of Exps 1-3 by CC3M validation R@1 (mean of both directions, 33.94) when Result 5 was run.
OURS_CHECKPOINT = "out/e2_both/seed2/best.pt"


class Judge:
    name = ""
    max_tokens = None  # how many text tokens the judge reads; longer texts are cut short

    @torch.no_grad()
    def raw_texts(self, texts: list[str]) -> torch.Tensor | None:
        """The text tower's own output, before any trained layer (None for a judge trained end to end, like SigLIP)"""
        return None

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(self.tokenizer(t)["input_ids"]) for t in texts]

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        distinct = list(dict.fromkeys(texts))  # each string once, in order of first appearance
        embedded = F.normalize(self._texts(distinct).float(), dim=-1)
        row = {t: i for i, t in enumerate(distinct)}
        return embedded[torch.tensor([row[t] for t in texts], device=embedded.device)]

    @torch.no_grad()
    def embed_images(self, images: list) -> torch.Tensor:
        return F.normalize(self._images(images).float(), dim=-1)


class Ours(Judge):
    def __init__(self, checkpoint: Path, device: str = "cuda"):
        self.name, self.checkpoint = "ours", checkpoint
        ckpt = load_checkpoint(checkpoint, device)
        self.model = model_from_checkpoint(ckpt).to(device).eval()
        text_encoder = TEXT_ENCODERS[text_encoder_for(ckpt.get("towers", towers()))]  # the one it was trained on
        self.image, self.text, self.device = ImageEncoder(device), text_encoder(device), device
        self.tokenizer, self.max_tokens = self.text.tokenizer, 96 if text_encoder is not GTEEncoder else 8192
        self.prompt = PROMPT if text_encoder is TextEncoder else ""  # EmbeddingGemma's task prefix counts as tokens too

    def raw_texts(self, texts):
        return self.text(texts)

    def count_tokens(self, texts):
        return [len(self.tokenizer(self.prompt + t)["input_ids"]) for t in texts]

    def _images(self, images):
        return self.model.encode_image(self.image(images).to(self.device))

    def _texts(self, texts):
        return self.model.encode_text(self.text(texts).to(self.device))


class NoLayer(Judge):
    """Our two towers with nothing trained: the first 768 numbers of the image features are DINOv2-B's CLS token"""

    def __init__(self, device: str = "cuda"):
        self.name = "no layer"
        self.image, self.text = ImageEncoder(device), TextEncoder(device)

    def _images(self, images):
        return self.image(images)[:, :768]

    def _texts(self, texts):
        return self.text(texts)


class SAIL(Judge):
    def __init__(self, device: str = "cuda"):
        self.name, self.device = "sail", device
        self.layer = load_sail().to(device)
        self.image, self.text = ImageEncoder(device, name="facebook/dinov2-large"), GTEEncoder(device)
        self.tokenizer, self.max_tokens = self.text.tokenizer, 8192

    def raw_texts(self, texts):
        return self.text(texts)

    def _images(self, images):
        return self.layer.encode_image(self.image(images, batch_size=64).to(self.device))

    def _texts(self, texts):
        return self.layer.encode_text(self.text(texts).to(self.device))


class _HuggingFaceDualEncoder(Judge):
    """CLIP and SigLIP: one model with an image and a text side, loaded from the Hugging Face hub"""

    text_kwargs: dict = {}

    def __init__(self, repo: str, device: str = "cuda"):
        from transformers import AutoModel, AutoProcessor
        self.model = AutoModel.from_pretrained(repo, dtype=torch.float16).to(device).eval()
        self.processor, self.device = AutoProcessor.from_pretrained(repo), device
        self.tokenizer = self.processor.tokenizer

    @staticmethod
    def _features(x):
        return x if torch.is_tensor(x) else x.pooler_output  # transformers 5 returns an output object

    def _images(self, images, batch_size: int = 64):
        return torch.cat([self._features(self.model.get_image_features(
            **self.processor(images=images[i:i + batch_size], return_tensors="pt").to(self.device, torch.float16)))
            for i in range(0, len(images), batch_size)])

    def _texts(self, texts, batch_size: int = 256):
        return torch.cat([self._features(self.model.get_text_features(
            **self.processor(text=texts[i:i + batch_size], truncation=True, return_tensors="pt", **self.text_kwargs).to(self.device)))
            for i in range(0, len(texts), batch_size)])


class CLIP(_HuggingFaceDualEncoder):
    text_kwargs = {"padding": True}

    def __init__(self, device: str = "cuda"):
        super().__init__(CLIP_REPO, device)
        self.name, self.max_tokens = "clip", 77


class SigLIP(_HuggingFaceDualEncoder):
    text_kwargs = {"padding": "max_length", "max_length": 64}  # SigLIP was trained with every text padded to 64 tokens

    def __init__(self, device: str = "cuda"):
        super().__init__(SIGLIP_REPO, device)
        self.name, self.max_tokens = "siglip", 64


def load_judge(name: str, out_dir: Path | None = None, device: str = "cuda") -> Judge:
    """name: ours | no layer | sail | clip | siglip. ours is OURS_CHECKPOINT, inside the project root (out_dir's parent)."""
    if name == "ours":
        return Ours(out_dir.parent / OURS_CHECKPOINT, device)
    return {"no layer": NoLayer, "sail": SAIL, "clip": CLIP, "siglip": SigLIP}[name](device)
