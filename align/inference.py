"""Inference: load trained heads and use them to search, score and classify."""

from functools import cached_property

import torch
import torch.nn.functional as F

from align.encoders import DEFAULT_TEXT_ENCODER, TEXT_ENCODERS, ImageEncoder, text_encoder_for, towers
from align.model import AlignModel
from align.training.checkpoint import load_checkpoint, model_from_checkpoint


class AlignInference:
    """The full pipeline, from raw input to the shared space:

        photo   -> DINOv2-B (frozen)       -> (1536,) -> image MLP -> (D,)
        caption -> EmbeddingGemma (frozen) -> (768,)  -> text MLP  -> (D,)    (or the text encoder it was trained on)

    Training never runs the towers: it reads their saved outputs. Here they run on every new input.
    """

    def __init__(self, model: AlignModel, device: str = "cuda", text_encoder: str = DEFAULT_TEXT_ENCODER):
        self.model = model.to(device).eval()
        self.device, self.text_encoder_name = device, text_encoder

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cuda") -> "AlignInference":
        ckpt = load_checkpoint(path, device)
        model = model_from_checkpoint(ckpt)
        print(f"loaded {path} (step {ckpt['step']}, {model.num_params() / 1e6:.1f}M params)")
        return cls(model, device, text_encoder_for(ckpt.get("towers", towers())))

    # The encoders are large, so each one is loaded only when it is first needed
    @cached_property
    def image_encoder(self) -> ImageEncoder:
        return ImageEncoder(self.device)

    @cached_property
    def text_encoder(self):
        return TEXT_ENCODERS[self.text_encoder_name](self.device)

    @torch.no_grad()
    def embed_images(self, images: list) -> torch.Tensor:
        """PIL images or file paths -> unit-length embeddings (N, D)"""
        return self.model.encode_image(self.image_encoder(images).to(self.device))

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        return self.model.encode_text(self.text_encoder(texts).to(self.device))

    def similarity(self, images: list, texts: list[str]) -> torch.Tensor:
        """(number of images, number of texts) cosine similarities. Good for ranking; not a probability."""
        return self.embed_images(images) @ self.embed_texts(texts).T

    def search(self, query: str, images: list, top_k: int = 5) -> list[tuple[object, float]]:
        """The images that fit the query best, best first."""
        scores = self.similarity(images, [query])[:, 0]
        best = scores.topk(min(top_k, len(images)))
        return [(images[i], score) for score, i in zip(best.values.tolist(), best.indices.tolist())]

    def classify(self, image, labels: list[str], template: str = "a photo of a {}.") -> dict[str, float]:
        """Zero-shot classification: which label's sentence fits the image best?

        The probabilities compare the given labels with each other and always sum to 1, even if none of them fits.
        """
        scores = self.similarity([image], [template.format(label) for label in labels])[0]
        probs = F.softmax(self.model.log_t.exp() * scores, dim=-1)
        return dict(zip(labels, probs.tolist()))
