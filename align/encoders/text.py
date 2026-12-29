"""The frozen text encoders, all trained on text only. Any of them can be the text side (train.text_encoder):

    embeddinggemma  EmbeddingGemma 1 (300M), a sentence-embedding model; ours by default      768 numbers
    gte-large       GTE-large-en-v1.5 (434M), a sentence-embedding model; SAIL's               1024 numbers
    qwen3-0.6b      Qwen3-0.6B-Base, a plain language model (next-word prediction only),     1024 numbers
                    its last hidden states averaged over the caption's tokens (kept; not in the main results)
    qwen3-embedding Qwen3-Embedding-0.6B, the same model trained further for sentence embedding 1024 numbers

Each makes its sentence feature as its own model card says: EmbeddingGemma the average over tokens and two linear
layers, GTE the first token, Qwen3-Embedding the last token.
"""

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


class LMEncoder:
    """A plain language model as the text side: Qwen3-0.6B-Base, trained only to predict the next word.
    The sentence feature is the average of its last hidden states over the caption's tokens."""

    NAME, DIM = "Qwen/Qwen3-0.6B-Base", 1024

    def __init__(self, device: str = "cuda"):
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.NAME)
        self.model = AutoModel.from_pretrained(self.NAME, dtype=dtype).to(device).eval()  # the transformer, no word head
        self.device = device

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 512, max_length: int = 96) -> torch.Tensor:
        """texts -> features (N, 1024), not normalised"""
        features = torch.empty(len(texts), self.DIM)
        by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        for start in range(0, len(texts), batch_size):
            rows = by_length[start:start + batch_size]
            tokens = self.tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=max_length,
                                    return_tensors="pt").to(self.device)
            hidden = self.model(**tokens).last_hidden_state.float()  # (B, T, 1024)
            mask = tokens["attention_mask"].unsqueeze(-1)  # (B, T, 1): 1 for real tokens, 0 for padding
            features[rows] = ((hidden * mask).sum(dim=1) / mask.sum(dim=1)).cpu()
        return features


class QwenEmbeddingEncoder:
    """Qwen3-Embedding-0.6B: Qwen3-0.6B-Base trained further to embed sentences (Zhang et al., 2025). As its model card
    says: left padding, the sentence feature is the last token (the end token its tokenizer adds). Its queries carry a
    one-sentence instruction; like EmbeddingGemma's sentence-similarity prefix, every caption gets the same one."""

    NAME, DIM = "Qwen/Qwen3-Embedding-0.6B", 1024
    PROMPT = "Instruct: Retrieve semantically similar text.\nQuery:"  # the card's format: f"Instruct: {task}\nQuery:{text}"

    def __init__(self, device: str = "cuda"):
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.NAME, padding_side="left")
        self.model = AutoModel.from_pretrained(self.NAME, dtype=dtype).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 512, max_length: int = 96) -> torch.Tensor:
        """texts -> features (N, 1024), not normalised (the layer on top starts with a LayerNorm)"""
        features = torch.empty(len(texts), self.DIM)
        by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        for start in range(0, len(texts), batch_size):
            rows = by_length[start:start + batch_size]
            tokens = self.tokenizer([self.PROMPT + texts[i] for i in rows], padding=True, truncation=True,
                                    max_length=max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**tokens).last_hidden_state  # (B, T, 1024); padding is on the left
            features[rows] = hidden[:, -1].float().cpu()  # the last token of every caption
        return features
