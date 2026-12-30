# Visual-text alignment

An image model and a text model, trained separately, cannot understand each other. **Freeze both, train one small layer on top, and you can search photos with words.** This project checks how far that goes: first with an aligned pair off the shelf ([SAIL](https://github.com/lezhang7/SAIL)), then with our own, trained on a laptop.

![Search with a caption, get photos back: before and after alignment](figures/search.gif)

*Search with a caption, get photos back. Both sides use the same two frozen models, DINOv2-L for photos and GTE-large for text; "after" adds SAIL's trained layer. The captions were drawn at random, and the search runs over the 1,288 openly licensed COCO test photos.*

It is a learning project: one experiment at a time, every number checked, and every result with the commands that recreate it. **The full write-up is [RESULTS.md](RESULTS.md).**

## What we found

1. **Off the shelf, it works.** SAIL's one trained layer turns DINOv2-L and GTE-large, at chance on their own, into a pair that finds the right caption 54.22% of the time among 25,000 (COCO R@1).
2. **It is fairly robust.** Changes to the photo barely matter; the wording of the caption matters more, and a swapped object most.
3. **You can make your own on a laptop.** DINOv2-B and EmbeddingGemma, both frozen, with a 6.8M-parameter layer trained on CC3M in minutes on an 8 GB GPU: COCO R@1 goes from 0.02% to 35.17%, and to 44.15% with model-written captions. Captions and data matter most; the recipe hardly at all; the smallest text tower we tried was the best.
4. **Alignment costs little and buys a lot.** Each side loses a little of what it knew alone (ImageNet probe −1.50 for SAIL, −4.42 for ours) and gains everything that needs the two sides to agree: zero-shot naming, agreement with people's ratings, shared neighbours.
5. **It is good for checking whether an image shows what its text says:** generated images, edited photos, filtering training data. It is not a realism score.
6. **It breaks on sentences.** It reads a caption as a bag of objects: word order, counts and positions are close to a coin flip, and "no" is mostly ignored ("there is no dog" still finds dogs).

## Setup

Developed with Python 3.13 on one RTX 4070 Laptop GPU (8 GB).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -q    # the unit tests, on the CPU
```

**Data.** COCO (Karpathy split) into `data/coco/`, left zipped:

```bash
mkdir -p data/coco && cd data/coco
wget -c https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
wget -c http://images.cocodataset.org/annotations/annotations_trainval2014.zip
wget -c http://images.cocodataset.org/zips/val2014.zip
cd ../..
```

CC3M is streamed from Hugging Face (`pixparse/cc3m-wds`) by `scripts/cache_cc3m.py`, one shard at a time, and only DINOv2's outputs are kept.

**Models**, into `models/`. SAIL and EmbeddingGemma are gated: accept their terms on Hugging Face and log in first.

```bash
.venv/bin/hf auth login
.venv/bin/hf download facebook/dinov2-base --local-dir models/dinov2-base
.venv/bin/hf download google/embeddinggemma-300m --local-dir models/embeddinggemma-300m
.venv/bin/hf download facebook/dinov2-large --local-dir models/dinov2-large          # SAIL's pair
.venv/bin/hf download Alibaba-NLP/gte-large-en-v1.5 --local-dir models/gte-large-en-v1.5
.venv/bin/hf download le723z/sail sail_dinov2l_gte.pt --local-dir models
```

## Train your own aligner

```bash
python scripts/cache_cc3m.py                           # DINOv2-B over every CC3M photo, once
python scripts/cache_cc3m.py --split validation
python scripts/prepare_data.py                         # pack the features, encode the captions with EmbeddingGemma
python scripts/train.py --config mlp                   # one MLP per side, SigLIP loss -> out/mlp/best.pt
python scripts/inference.py --mode search --images photos/ --text "a dog on a beach"
```

Every option is in [configs/mlp.yaml](configs/mlp.yaml) and can be overridden from the command line (`python scripts/train.py --config mlp train.seed=1`). Each result in [RESULTS.md](RESULTS.md) ends with the commands that recreate it. Run one GPU job at a time: two together can run out of memory on 8 GB.

## Layout

| Path | Contents |
| --- | --- |
| `align/` | The package: data, frozen encoders, the trained layer, training loop, evaluation, judges |
| `configs/` | Training configs |
| `scripts/` | One script per experiment; each one's docstring says how to run it and what it writes |
| `tests/` | Unit tests |
| `figures/` | The figures in RESULTS.md |
| `RESULTS.md` | The results, one question at a time |

`data/`, `models/`, `out/` (trained layers) and `results/` (every raw output) are made by the scripts and not kept in git.

## Credits

The models and methods this builds on: [SAIL](https://arxiv.org/abs/2412.04616) (Zhang et al., CVPR 2025), [DINOv2](https://arxiv.org/abs/2304.07193), [EmbeddingGemma](https://arxiv.org/abs/2509.20354), [GTE](https://arxiv.org/abs/2308.03281), [SigLIP](https://arxiv.org/abs/2303.15343), [LiT](https://arxiv.org/abs/2111.07991), [the Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987), [DreamLIP](https://arxiv.org/abs/2403.17007)'s captions, and Polaris, the human ratings from [the Polos paper](https://arxiv.org/abs/2402.18091). RESULTS.md credits each where it is used.

Photos in the figures come from Flickr through COCO, all CC BY 2.0, CC BY-SA 2.0 or with no known copyright restrictions.
