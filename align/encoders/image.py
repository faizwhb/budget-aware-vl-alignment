"""The frozen image encoder: DINOv2-B (ours) or DINOv2-L (SAIL's). Both trained on images only."""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T
from transformers import AutoModel

NAME = "facebook/dinov2-base"
MODELS = Path(__file__).resolve().parents[2] / "models"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

preprocess = T.Compose([
    T.Resize(256, T.InterpolationMode.BICUBIC),  # shorter side to 256
    T.CenterCrop(224),  # 224 x 224 = 16 x 16 patches of 14 pixels
    T.PILToTensor(),
])


class ImageEncoder:
    """Features = CLS token and the mean of the patch tokens, side by side: 1536 numbers for DINOv2-B, 2048 for -L."""

    def __init__(self, device: str = "cuda", name: str = NAME):
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(MODELS / name.split("/")[-1], dtype=dtype).to(device).eval()
        self.device, self.dtype = device, dtype
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images: list, batch_size: int = 128) -> torch.Tensor:
        """images: PIL images or file paths -> features (N, 2 * width)"""
        features = []
        for start in range(0, len(images), batch_size):
            batch = [x if isinstance(x, Image.Image) else Image.open(x) for x in images[start:start + batch_size]]
            features.append(self.encode_pixels(torch.stack([preprocess(x.convert("RGB")) for x in batch])).cpu())
        return torch.cat(features)

    @torch.no_grad()
    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: (B, 3, 224, 224) uint8, from preprocess -> features (B, 2 * width), on the encoder's device"""
        pixels = (pixels.to(self.device).float() / 255 - self.mean) / self.std
        tokens = self.model(pixel_values=pixels.to(self.dtype)).last_hidden_state.float()  # (B, 1 + 256, width)
        cls, patches = tokens[:, 0], tokens[:, 1:]
        return torch.cat([cls, patches.mean(dim=1)], dim=1)  # (B, 2 * width)
