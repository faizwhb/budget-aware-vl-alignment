"""The frozen text encoders, both trained on text only: EmbeddingGemma 1 (ours) and GTE-large (SAIL's)."""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

NAME = "google/embeddinggemma-300m"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models/embeddinggemma-300m"
PROMPT = "task: sentence similarity | query: "  # EmbeddingGemma expects a task prefix


class TextEncoder:
    NAME, DIM = NAME, 768

    def __init__(self, device: str = "cuda"):
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32  # its model card rules out float16
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModel.from_pretrained(MODEL_DIR, dtype=dtype).to(device).eval()
        # EmbeddingGemma ends with two plain linear layers, stored in their own files
        self.dense = [load_file(MODEL_DIR / name / "model.safetensors")["linear.weight"].to(device).float()
                      for name in ("2_Dense", "3_Dense")]
        self.device = device

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 512, max_length: int = 96) -> torch.Tensor:
        """texts -> unit-length features (N, 768)"""
        features = torch.empty(len(texts), self.DIM)
        by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        for start in range(0, len(texts), batch_size):
            rows = by_length[start:start + batch_size]
            tokens = self.tokenizer([PROMPT + texts[i] for i in rows], padding=True, truncation=True,
                                    max_length=max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**tokens).last_hidden_state.float()  # (B, T, 768)
            mask = tokens["attention_mask"].unsqueeze(-1)  # (B, T, 1): 1 for real tokens, 0 for padding
            x = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # average over the real tokens
            for weight in self.dense:
                x = x @ weight.T
            features[rows] = F.normalize(x, dim=-1).cpu()  # back to the original order
        return features


class GTEEncoder:
    """SAIL's frozen text encoder: GTE-large-en-v1.5. Its sentence feature is the first token."""

    NAME, DIM = "Alibaba-NLP/gte-large-en-v1.5", 1024

    def __init__(self, device: str = "cuda", by_length: bool = False):
        """by_length: batch captions of similar length together (much faster on millions of captions). Off by
        default, so the COCO features of Results 1 and 2 are encoded exactly as they were."""
        path = MODEL_DIR.parent / "gte-large-en-v1.5"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, dtype=dtype).to(device).eval()
        self.device, self.by_length = device, by_length

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        """texts -> features (N, 1024), not normalised (the layer on top starts with a LayerNorm)"""
        features = torch.empty(len(texts), self.DIM)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i])) if self.by_length else list(range(len(texts)))
        for start in range(0, len(texts), batch_size):
            rows = order[start:start + batch_size]
            tokens = self.tokenizer([texts[i] for i in rows], padding=True, truncation=True, return_tensors="pt").to(self.device)
            features[rows] = self.model(**tokens).last_hidden_state[:, 0].float().cpu()  # (B, 1024)
        return features
