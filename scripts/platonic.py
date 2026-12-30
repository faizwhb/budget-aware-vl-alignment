"""Result 4: our encoders and layers on the Platonic Representation Hypothesis's own test (Huh et al., ICML 2024).

Usage:
    python scripts/platonic.py <ckpt> ...      # -> results/platonic/scores.json

Platonic trains nothing: it measures how similar a vision model and a language model already are, with mutual kNN
(k = 10) on 1,024 Wikipedia image-caption pairs (minhuh/prh, branch wit_1024, the first caption of each image).
Its method, reimplemented from its code (github.com/minyoungg/platonic-rep):
    features of every layer; clip outliers at the 95th percentile of |value|; unit length;
    mutual kNN for every (vision layer, language layer) combination; report the best.
Our towers and trained layers give one output each, so for them there is nothing to choose. For reference, the paper's
own pairing is DINOv2 against BLOOMZ-560M (the smallest language model of its set), best layers.
"""

import io
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.encoders import TEXT_ENCODERS, text_encoder_for, towers  # noqa: E402
from align.encoders.image import IMAGENET_MEAN, IMAGENET_STD, MODELS, preprocess  # noqa: E402
from align.encoders.text import GTEEncoder  # noqa: E402
from align.model.sail import load_sail  # noqa: E402
from align.training.checkpoint import load_checkpoint, model_from_checkpoint  # noqa: E402

OUT, RAW = ROOT / "results/platonic", ROOT / "data/platonic"
LLM = "bigscience/bloomz-560m"


def load_pairs():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    from PIL import Image
    files = sorted(f for f in list_repo_files("minhuh/prh", repo_type="dataset", revision="wit_1024") if f.endswith(".parquet"))
    rows = [r for f in files for r in pq.read_table(hf_hub_download("minhuh/prh", f, repo_type="dataset", revision="wit_1024", local_dir=RAW)).to_pylist()]

    def small(raw):  # some images are 2048 x 5000 pixels; every model here resizes to 256 or less anyway
        photo = Image.open(io.BytesIO(raw))
        photo.draft("RGB", (512, 512))
        photo = photo.convert("RGB")
        photo.thumbnail((512, 512))
        return photo
    return [small(r["image"]["bytes"]) for r in rows], [str(r["text"][0]) for r in rows]


def remove_outliers(x: torch.Tensor, q: float = 0.95) -> torch.Tensor:
    """Platonic's exact version: clip every value to the q-th percentile of |values| over the whole tensor"""
    limit = x.reshape(-1).abs().sort().values[int(q * x.numel())]
    return x.clamp(-limit, limit)


def mutual_knn(a: torch.Tensor, b: torch.Tensor, k: int = 10) -> float:
    def neighbours(x):
        s = x @ x.T
        s.fill_diagonal_(-1e8)
        return torch.zeros_like(s).scatter_(1, s.topk(k, dim=1).indices, 1.0)
    return ((neighbours(a) * neighbours(b)).sum(1) / k).mean().item()


def score(xs: list, ys: list) -> dict:
    """xs, ys: one (N, D) tensor per layer. The best over all layer pairs, as Platonic does."""
    prepare = lambda f: F.normalize(remove_outliers(f.cuda().float()), dim=-1)
    xs, ys = [prepare(x) for x in xs], [prepare(y) for y in ys]
    per_pair = {(i, j): mutual_knn(x, y) for i, x in enumerate(xs) for j, y in enumerate(ys)}
    (i, j), best = max(per_pair.items(), key=lambda kv: kv[1])
    return {"mutual kNN@10": round(best, 4), "best layers": [i, j] if len(per_pair) > 1 else None}


@torch.no_grad()
def vision_layers(name: str, images: list, batch_size: int = 64):
    """CLS token after every block (Platonic's choice), and our feature (CLS + patch mean) from the last block"""
    model = AutoModel.from_pretrained(MODELS / name, dtype=torch.float16).cuda().eval()
    mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
    layers, ours = None, []
    for start in range(0, len(images), batch_size):
        x = ((torch.stack([preprocess(im) for im in images[start:start + batch_size]]).cuda().float() / 255 - mean) / std).half()
        out = model(pixel_values=x, output_hidden_states=True)
        cls = [h[:, 0].float().cpu() for h in out.hidden_states[1:]]  # one per block
        layers = cls if layers is None else [torch.cat([a, b]) for a, b in zip(layers, cls)]
        last = out.last_hidden_state.float()
        ours.append(torch.cat([last[:, 0], last[:, 1:].mean(1)], 1).cpu())
    del model
    torch.cuda.empty_cache()
    return layers, torch.cat(ours)


@torch.no_grad()
def llm_layers(texts: list[str], batch_size: int = 16):
    """The average over tokens of every hidden state (embeddings included), as Platonic does for language models"""
    tokenizer = AutoTokenizer.from_pretrained(LLM)
    model = AutoModel.from_pretrained(LLM, dtype=torch.float32).cuda().eval()  # in float16 BLOOM's hidden states overflow
    layers = None
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        mask = tokens["attention_mask"].unsqueeze(-1)
        average = [((h.float() * mask).sum(1) / mask.sum(1)).cpu() for h in model(**tokens, output_hidden_states=True).hidden_states]
        layers = average if layers is None else [torch.cat([a, c]) for a, c in zip(layers, average)]
    del model
    torch.cuda.empty_cache()
    return layers


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", help="our trained layers (out/<run>/seed<n>/best.pt)")
    checkpoints = parser.parse_args().checkpoints
    OUT.mkdir(parents=True, exist_ok=True)
    images, texts = load_pairs()
    results = {"pairs": len(images), "k": 10, "chance": round(10 / (len(images) - 1), 4)}
    base_layers, base = vision_layers("dinov2-base", images)
    large_layers, large = vision_layers("dinov2-large", images)
    text = {}
    for name in TEXT_ENCODERS:
        encoder = TEXT_ENCODERS[name]()
        # the Qwen3 models' default batch (512) is for short CC3M captions; the longer WIT texts at 512 do not fit in 8 GB
        text[name] = encoder(texts, batch_size=64) if name.startswith("qwen3") else encoder(texts)
        del encoder
        torch.cuda.empty_cache()
    gte_256 = GTEEncoder()
    gte_256.tokenizer.model_max_length = 256  # as the first run of this test
    text["gte-large"] = gte_256(texts)
    del gte_256
    bloom = llm_layers(texts)

    results["Platonic method: DINOv2-L (best layer) x BLOOMZ-560M (best layer)"] = score(large_layers, bloom)
    results["Platonic method: DINOv2-B (best layer) x BLOOMZ-560M (best layer)"] = score(base_layers, bloom)
    results["Platonic method: DINOv2-B (best layer) x EmbeddingGemma"] = score(base_layers, [text["embeddinggemma"]])
    results["no layer: DINOv2-B (CLS + patch mean) x EmbeddingGemma"] = score([base], [text["embeddinggemma"]])
    results["no layer: DINOv2-B (CLS + patch mean) x GTE-large"] = score([base], [text["gte-large"]])
    results["no layer: DINOv2-B (CLS + patch mean) x Qwen3-0.6B-Base"] = score([base], [text["qwen3-0.6b"]])
    results["no layer: DINOv2-B (CLS + patch mean) x Qwen3-Embedding-0.6B"] = score([base], [text["qwen3-embedding"]])
    results["no layer: DINOv2-L (CLS + patch mean) x GTE-large"] = score([large], [text["gte-large"]])
    sail = load_sail().cuda()
    results["SAIL: after its layer"] = score([sail.encode_image(large.cuda())], [sail.encode_text(text["gte-large"].cuda())])
    for path in checkpoints:
        ckpt = load_checkpoint(path, "cuda")
        model = model_from_checkpoint(ckpt).cuda().eval()
        t = text[text_encoder_for(ckpt.get("towers", towers()))]
        results[f"ours: {Path(path).parent.parent.name}/{Path(path).parent.name}"] = score([model.encode_image(base.cuda())], [model.encode_text(t.cuda())])
    (OUT / "scores.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
