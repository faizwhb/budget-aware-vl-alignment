"""The frozen text encoder: EmbeddingGemma (version 1, trained on text only)."""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

NAME = "google/embeddinggemma-300m"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models/embeddinggemma-300m"
PROMPT = "task: sentence similarity | query: "  # EmbeddingGemma expects a task prefix


class TextEncoder:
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
        features = torch.empty(len(texts), 768)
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
