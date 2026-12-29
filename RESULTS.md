# Results

Only results we have verified go here. For each one: the claim, the exact numbers, how it was verified, and the files it comes from. Recalls are in percent.

---

## 1. Unimodal encoders don't align on their own; one trained layer on top of them does (SAIL)

**Claim.** An image encoder and a text encoder that never saw each other's data give no image-text match at all. Training a single layer on top, with both encoders frozen, makes them retrieve each other well. This result is purely SAIL's, not ours.

**Setup.**
- **Image encoder:** DINOv2-L, trained on images only, frozen. Input to the layer: CLS token and mean of the patch tokens, 2,048-d.
- **Text encoder:** GTE-large-en-v1.5, trained on text only, frozen. Input to the layer: the first token, 1,024-d.
- **Layer:** SAIL's released layer (`sail_dinov2l_gte.pt`). 109,109,250 parameters, trained on 23M image-text pairs (Zhang, Yang & Agrawal, CVPR 2025, arXiv 2412.04616).
- **Test:** COCO Karpathy test, 5,000 photos and 25,000 captions (5 per photo).

| | Photo → caption R@1 | Caption → photo R@1 | Photo → caption R@10 | Caption → photo R@10 |
|---|---|---|---|---|
| No layer: DINOv2-L CLS vs GTE-large (both 1,024-d) | 0.06 | 0.04 | 0.20 | 0.18 |
| SAIL's layer, untrained (random weights, seed 0) | 0.04 | 0.02 | 0.18 | 0.19 |
| **SAIL's trained layer** | **54.22** (54.28 if ties count as hits) | **42.73** | 87.96 | 79.20 |
| Chance | 0.02 | 0.02 | 0.20 | 0.20 |

- **Without the trained layer, there is no signal.** A photo's mean cosine with its own captions is −0.00086, the same as with any caption (−0.00102). The no-layer R@1 is 3 hits out of 5,000 photos and 9 out of 25,000 captions. The expected counts by chance are 1 and 5.
- **The architecture alone does nothing.** The same layer with random weights is also at chance.
- **With the trained layer:** R@5 is 79.80 (photo → caption) and 69.76 (caption → photo).
- **SAIL's own reported numbers** are 54.1 / 42.7 (GitHub README; the COCO split is not stated).

**How it was verified (Dec 28, 2026).**
- **Recomputed from the cached features** (`results/before_after/feats_5000.pt`: DINOv2-L 5,000 × 2,048, GTE-large 25,000 × 1,024).
- **Precision:** float32 on GPU, float32 on CPU and float64 on CPU all give the same values.
- **Ties:** COCO test has 136 caption strings that appear more than once. Identical strings get identical embeddings, so for 12 photos two captions share the top score. For 3 of them (photos 2058, 2357 and 3061), the tie is between the photo's own caption and the same sentence written for another photo. Counting those ties as misses gives 54.22; counting them as hits gives 54.28. The 54.26 stored in `results/before_after/results_5000.json` is the arbitrary order `topk` returned. Caption → photo has no ties.
- **Naming:** `results_5000.json` calls the untrained-layer row "before". `no_layer_5000.json` ("CLS only") holds the no-layer row. Both match the recomputed values.

**Figure.** ![Before and after alignment](figures/search.gif)

What the figure shows:
- **The searches:** caption → photo search with SAIL's two encoders, before (no layer) and after (SAIL's trained layer). Six captions, one per COCO topic (animal, vehicle, food, sports, furniture, outdoor), drawn at random with a fixed seed (7), not chosen by result.
- **The collection:** the **1,288 openly licensed** COCO test photos (CC BY 2.0, CC BY-SA 2.0 or no known copyright), the only ones a public figure may show. Both the 4 photos shown and the rank under them come from this collection. (Until Dec 28 the label counted ranks among all 5,000 photos while the photos came from the 1,288; fixed by relabelling.)
- **Easier than the table:** recall in this smaller collection is higher than in the 5,000-photo table above.

| Topic | Rank of its own photo before (of 1,288) | After (of 1,288) |
|---|---|---|
| Animal | 965 | 1 |
| Vehicle | 244 | 20 |
| Food | 569 | 2 |
| Sports | 969 | 2 |
| Furniture | 919 | 1 |
| Outdoor | 737 | 1 |

Gif data: `results/sail/figure_data.json` (from `scripts/sail_coco.py`); drawing: `scripts/sail_figures.py`.

### Recall falls as the collection grows

**Setup.**
- **Search:** caption → photo, with SAIL's two encoders, without a layer (before) and with SAIL's trained layer (after).
- **Collections:** each caption is searched among its own photo plus n − 1 other photos drawn at random from the 5,000 COCO test photos, for n from 10 to 5,000.
- **Average:** recall is the exact average over all such collections (hypergeometric), not a sample, over all 25,000 captions.

**Result.**
- **Bigger collection, lower recall:** only the number of wrong photos grows, so a recall figure means nothing without its collection size. After alignment, R@1 falls from 98.07% among 10 photos to 42.73% among 5,000.
- **Without the layer**, R@1 stays near chance (1/n): 9.92% among 10 photos (chance 10%) and 0.04% among 5,000 (chance 0.02%; 9 of 25,000 captions).

![Recall by collection size](figures/recall_by_size.png)

Recreate:
```bash
python scripts/sail_coco.py              # once: encodes COCO test with DINOv2-L and GTE-large
python scripts/sail_recall_by_size.py    # -> results/sail/recall_by_size.json, figures/recall_by_size.png
```

### Cross-modal semantics before and after alignment

*Our test, on SAIL's released model: a classifier trained on one modality, applied to the other.*

**Setup.**
- **Labels:** each COCO photo's topic is the supercategory (animal, vehicle, food, ...) with the largest total box area, people left out. That gives 11 topics; 4,930 of the 5,000 test photos have one.
- **Classifier:** a linear probe (logistic regression), trained on Karpathy val and tested on Karpathy test. Its L2 penalty is chosen on the last 20% of the training split (split by photo), never on test data.
- **Across modalities:** trained on captions and tested on photos, and the other way round.
- **Before and after:** without a layer (DINOv2-L's CLS token against GTE's first token, both 1,024-d) and with SAIL's trained layer.

**Result.**

| Probe | No layer | SAIL's layer | Always the commonest topic |
|---|---|---|---|
| Trained on captions, tested on photos | 15.38 | **77.55** | 17.06 |
| Trained on photos, tested on captions | 13.79 | **70.67** | 17.06 |

- **Before:** a probe from one modality is useless on the other, below even always answering the commonest topic.
- **After:** a probe trained on captions only classifies photos at 77.55%.
- **The same thing, as a picture:** one line fitted to separate animal from vehicle captions (L2 penalty 1e-3), then applied to 772 animal and 902 vehicle test photos. Before the layer, 62.49% of photos fall on the correct side (always guessing "vehicle" gives 53.9%). After the layer, 95.34% do; the line separates the captions themselves at 95.10%.

![A line fitted on captions, applied to photos](figures/shared_line.png)

Recreate:
```bash
python scripts/sail_coco.py              # -> results/sail/coco.json (probes and line test), results/sail/figure_data.json
python scripts/sail_figures.py           # -> figures/shared_line.png (and the search gif)
```

**Files.**
- **Scripts:** `scripts/sail_coco.py` (the numbers), `scripts/sail_recall_by_size.py` (recall by collection size) and `scripts/sail_figures.py` (the gif and the line figure). Package parts: `align/data/coco.py`, `align/model/sail.py`, `align/encoders/`, `align/evaluation/{retrieval,probes}.py`.
- **Results:** `results/sail/coco.json` (numbers), `results/sail/figure_data.json` (figure data), `results/sail/features_{val,test}.pt` (encoder outputs).
- **Weights:** `models/sail_dinov2l_gte.pt` (loads with `strict=True`).

**Clean scripts checked (Dec 29):**
- **Every number reproduced:** `scripts/sail_coco.py` gives every value in this section at the precision shown here. That covers the recall table, the mean cosines, both probes, the line test with its histograms, and the six searches (same photos, same top 4, same ranks).
- **Encoders:** checked on a sample of 100 val and 100 test photos (every 50th) and their 1,000 captions, re-encoded with `align/encoders/` and compared with the cached features. The lowest cosine is 0.99996 for photos and 0.999998 for captions; the small differences come from float16 with different batches. All numbers above are computed from the cached features (`results/sail/features_{val,test}.pt`, copied from `results/features/`).
