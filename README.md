# Visual-text alignment

An image model and a text model, trained separately, cannot understand each other. **Freeze both, train one small layer on top, and you can search photos with words.** This project checks how far that goes: first with an aligned pair off the shelf ([SAIL](https://github.com/lezhang7/SAIL)), then with our own, trained on a laptop.

![Search with a caption, get photos back: before and after alignment](figures/search.gif)

*Search with a caption, get photos back. Both sides use the same two frozen models, DINOv2-L for photos and GTE-large for text; "after" adds SAIL's trained layer. The captions were drawn at random, and the search runs over the 1,288 openly licensed COCO test photos.*

It is a learning project: one experiment at a time, every number checked, and every result with the commands that recreate it. Each section below answers one question, and its answer leads to the next: the takeaway first, then what we did and the exact numbers, then the catch. Recalls are in percent. How each number was checked, the commands that recreate it and its files are folded under each result.

## The story, one question at a time

1. **[Take an aligned pair off the shelf: does it work?](#1-take-an-aligned-pair-off-the-shelf-does-one-trained-layer-make-two-strangers-understand-each-other-sail)** SAIL's one trained layer turns DINOv2-L and GTE-large, at chance on their own, into a pair that finds the right caption 54.22% of the time among 25,000.
2. **[How robust is it?](#2-how-robust-is-it-changed-captions-and-changed-photos-sail)** Changes to the photo barely matter; the wording of the caption matters more, and a swapped object most.
3. **[Can you make your own, on a laptop?](#3-can-you-make-your-own-aligner-on-a-laptop)** Yes: DINOv2-B, EmbeddingGemma and a 6.8M-parameter layer trained on CC3M in minutes. Then what matters: model-written captions (+8.98 on COCO), the text tower (the smallest one is best), the recipe (hardly at all), data (more helps) against layer size (mostly learns CC3M), and cleaning (half the pairs keep almost everything).
4. **[What does alignment cost, and what does it buy?](#4-what-does-alignment-cost-and-what-does-it-buy)** A little of what each side knows alone (ImageNet probe −1.50 for SAIL, −4.42 for ours); everything that needs the two sides to agree (zero-shot naming, agreement with people, shared neighbours).
5. **[What is it good for?](#5-what-is-it-good-for-does-the-image-show-what-its-text-says)** Checking whether an image shows what its text says: generated images, edited photos, filtering training data. Not a realism score.
6. **[Where does it break?](#6-where-does-it-break)** It reads a caption as a bag of objects: word order, counts and positions are close to a coin flip, and "no" is mostly ignored ("there is no dog" still finds dogs). The published benchmarks agree: on SugarCrepe and Winoground ours is level with CLIP ViT-B/32, weaknesses included.

Then: [takeaways](#takeaways), [setup](#setup), [extras](#extras-results-that-are-not-part-of-the-story) and [credits](#credits).

---

## 1. Take an aligned pair off the shelf: does one trained layer make two strangers understand each other? (SAIL)

> **Yes.** DINOv2-L and GTE-large never saw each other's data and are at chance (0.06% R@1). With SAIL's one trained layer on top, both still frozen, a photo finds its caption first 54.22% of the time among 25,000.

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

<details><summary>How it was verified (Dec 28, 2026)</summary>

- **Recomputed from the cached features** (`results/before_after/feats_5000.pt`: DINOv2-L 5,000 × 2,048, GTE-large 25,000 × 1,024).
- **Precision:** float32 on GPU, float32 on CPU and float64 on CPU all give the same values.
- **Ties:** COCO test has 136 caption strings that appear more than once. Identical strings get identical embeddings, so for 12 photos two captions share the top score. For 3 of them (photos 2058, 2357 and 3061), the tie is between the photo's own caption and the same sentence written for another photo. Counting those ties as misses gives 54.22; counting them as hits gives 54.28. The 54.26 stored in `results/before_after/results_5000.json` is the arbitrary order `topk` returned. Caption → photo has no ties.
- **Naming:** `results_5000.json` calls the untrained-layer row "before". `no_layer_5000.json` ("CLS only") holds the no-layer row. Both match the recomputed values.

</details>

**Figure:** the animation at the top of this page.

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

<details><summary>Recreate</summary>

```bash
python scripts/sail_coco.py              # once: encodes COCO test with DINOv2-L and GTE-large
python scripts/sail_recall_by_size.py    # -> results/sail/recall_by_size.json, figures/recall_by_size.png
```

</details>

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

<details><summary>Recreate</summary>

```bash
python scripts/sail_coco.py              # -> results/sail/coco.json (probes and line test), results/sail/figure_data.json
python scripts/sail_figures.py           # -> figures/shared_line.png (and the search gif)
```

</details>

<details><summary>Files</summary>

- **Scripts:** `scripts/sail_coco.py` (the numbers), `scripts/sail_recall_by_size.py` (recall by collection size) and `scripts/sail_figures.py` (the gif and the line figure). Package parts: `align/data/coco.py`, `align/model/sail.py`, `align/encoders/`, `align/evaluation/{retrieval,probes}.py`.
- **Results:** `results/sail/coco.json` (numbers), `results/sail/figure_data.json` (figure data), `results/sail/features_{val,test}.pt` (encoder outputs).
- **Weights:** `models/sail_dinov2l_gte.pt` (loads with `strict=True`).

</details>

<details><summary>Clean scripts checked (Dec 29)</summary>

- **Every number reproduced:** `scripts/sail_coco.py` gives every value in this section at the precision shown here. That covers the recall table, the mean cosines, both probes, the line test with its histograms, and the six searches (same photos, same top 4, same ranks).
- **Encoders:** checked on a sample of 100 val and 100 test photos (every 50th) and their 1,000 captions, re-encoded with `align/encoders/` and compared with the cached features. The lowest cosine is 0.99996 for photos and 0.999998 for captions; the small differences come from float16 with different batches. All numbers above are computed from the cached features (`results/sail/features_{val,test}.pt`, copied from `results/features/`).

</details>

> **The catch.** This is SAIL's result, measured by us; SAIL's layer has 109,109,250 parameters and saw 23M pairs. Whether you can get there cheaply is question 3.

---

## 2. How robust is it? Changed captions and changed photos (SAIL)

> **Photos, very; captions, much less.** JPEG, greyscale, blur and cropping cost SAIL 1.52–6.76 points of R@1. A few typos cost 13.94, more than shuffling every word into nonsense (7.28), and swapping one object costs 25.98.

**Claim.** After alignment, SAIL is robust to changes that keep a photo's content: JPEG, greyscale, blur and cropping cost 1.52–6.76 points of R@1. It is much less robust to the wording of a caption. A typo or a rewrite in the same meaning costs more than shuffling the words into nonsense, and swapping one object costs the most.

**Setup.**
- **Model:** SAIL, as in Result 1.
- **Test:** COCO Karpathy test with **one caption per photo** (its first), so unchanged R@1 is 41.08 (caption → photo) and 38.82 (photo → caption), not 54.22 / 42.73 as in Result 1.
- **One change at a time:** each changed caption searches the 5,000 unchanged photos; each changed photo searches the 5,000 unchanged first captions.
- **Swaps** apply only to captions with a word from the swap table, so those rows use fewer photos, compared with the unchanged captions of the same photos.
- **Head to head:** how often the original is closer than its changed version (caption rows: to the photo; photo rows: to the caption). 50 = cannot tell them apart.
- **How the changes are made** (`align/data/changes.py`, seed 0):
  - **Rewrites:** Qwen2.5-1.5B-Instruct, greedy, asked to keep every fact and add nothing.
  - **Typos:** two neighbouring letters swapped in a quarter of the words (at least one), in words longer than 3 letters.
  - **Shuffle:** all words in random order.
  - **Swaps:** the first word found in a fixed table of 40 object words or 12 colour words.
  - **Photos:** JPEG quality 8; Gaussian blur radius 4; centre 60% crop; grey box over the largest non-person object (COCO's boxes).

**Result.**

| Change | Photos | R@1 changed | R@1 unchanged, same photos | Change in R@1 | Original wins head to head |
|---|---|---|---|---|---|
| **Captions, same meaning** (caption → photo) | | | | | |
| Written by another person (COCO's 2nd caption) | 5,000 | 43.30 | 41.08 | +2.22 | 48.58 |
| Rewritten by a language model | 5,000 | 32.06 | 41.08 | −9.02 | 69.70 |
| Typos in a quarter of the words | 5,000 | 27.14 | 41.08 | −13.94 | 77.38 |
| **Captions, meaning broken** | | | | | |
| Word order shuffled | 5,000 | 33.80 | 41.08 | −7.28 | 73.32 |
| One colour swapped | 951 | 32.70 | 46.06 | −13.36 | 78.65 |
| One object swapped | 3,410 | 14.84 | 40.82 | −25.98 | 94.99 |
| **Photos, same content** (photo → caption) | | | | | |
| Heavy JPEG (quality 8) | 5,000 | 37.30 | 38.82 | −1.52 | 47.16 |
| Greyscale | 5,000 | 36.94 | 38.82 | −1.88 | 60.10 |
| Blur (Gaussian, radius 4) | 5,000 | 33.84 | 38.82 | −4.98 | 54.38 |
| Cropped to the centre 60% | 5,000 | 32.06 | 38.82 | −6.76 | 73.02 |
| **Photo, content removed** | | | | | |
| Main object hidden (grey box over the largest non-person object) | 4,930 | 22.98 | 38.72 | −15.74 | 73.33 |

- **What the ideal is:** for a change that keeps the meaning, 50 is ideal. Another person's caption (48.58) is right, because both captions are true; heavy JPEG (47.16) is also indistinguishable. For a change that breaks the meaning or removes content, higher is better.
- **Hidden objects:** with the main object hidden, the caption prefers the original photo only 73.33% of the time, about the same as for a photo cropped to its centre (73.02).
- **Word order:** a shuffled, meaningless caption (−7.28) loses less than a caption with a few typos (−13.94). Of the three changes that break the meaning, word order is the one SAIL notices least: the photo prefers its original caption 73.32% of the time, against 78.65% for a colour swap and 94.99% for an object swap.
- **Rewrites:** in a hand check of 24 rewrites, the language model changed a fact in about 5 (from our notes; not re-checked). Part of the −9.02 may be the rewrites' fault, not SAIL's.

![R@1 after alignment, unchanged vs changed](figures/robustness.png)

Left: R@1, unchanged (grey) against changed (blue). Right: the head-to-head share, with 50% dashed.

<details><summary>Recreate</summary>

```bash
python scripts/sail_coco.py                      # once: the unchanged features
python scripts/sail_robustness.py                # rewrite, encode, score -> results/sail/robustness.json, figures/robustness.png
```

</details>

<details><summary>Clean script checked (Dec 29)</summary>

- **Changes:** every changed caption from `align/data/changes.py` is word-for-word the one used before (all six caption sets), and the 4,930 photos with a main object are the same.
- **Encoders:** re-encoded on a sample (every 50th photo, 100 photos): the lowest cosine against the cached features is 0.99876 (blur) for photos and 0.999998 for captions. Scores use the cached features.
- **Corrected: word order shuffled.** The cached features of the shuffled captions did not come from the shuffles the code makes (lowest cosine 0.81 on the sample; the earlier shuffle could not be recovered). They were re-encoded from the code's shuffles: R@1 34.08 → 33.80, head to head 73.42 → 73.32.
- **One encoding of the unchanged captions:** the old run encoded the 5,000 first captions separately from Result 1; 2,337 came out bit-identical, the rest differ by float16 noise (lowest cosine 0.999997). The clean script uses Result 1's encoding, which moves other rows by at most 0.04 points (2 photos), e.g. unchanged photo → caption R@1 38.84 → 38.82.

</details>

<details><summary>Files</summary>

`scripts/sail_robustness.py`, `align/data/changes.py`; results `results/sail/{robustness.json, rewrites.json, changed.pt}`.

</details>

> **The catch.** A language-model rewrite in the same meaning costs 9.02, but in a hand check of 24 rewrites about 5 changed a fact, so part of that is the rewrites' fault.

---

## 3. Can you make your own aligner, on a laptop?

> **Yes.** Two frozen backbones, cached once, and a 6.8M-parameter layer trained on CC3M in minutes on one 8 GB laptop GPU: COCO R@1 goes from 0.02% to 35.17%, and to 44.15% with model-written captions.

**Idea.** Pick any image backbone and any text backbone, trained separately. Freeze both, and run each over your image-caption pairs **once**, saving the outputs. Training then never touches the backbones: it reads the saved vectors and trains one small layer per side to bring the two spaces together. Every run below took 6–94 minutes on one 8 GB laptop GPU (RTX 4070 Laptop).

**Our choice.**

| Step | What |
|---|---|
| Image backbone (frozen) | DINOv2-B (`facebook/dinov2-base`, 86,580,480 parameters). Feature: CLS token and mean of the patch tokens, 1,536-d. |
| Text backbone (frozen) | EmbeddingGemma 1 (`google/embeddinggemma-300m`, 307,581,696 parameters; text only). Feature: as its model card says, the mean over the tokens, its two linear layers, unit length; prompt `task: sentence similarity \| query: `. 768-d. |
| 1. Cache, once | CC3M training set: 2,905,954 image-caption pairs. Saved as float16: images 8.93 GB, captions 4.46 GB (`data/cc3m_features/`). |
| 2. Align, cheaply | One MLP per side: LayerNorm → Linear 2,048 → GELU → Linear 512, unit length. 6,825,474 trained parameters in total, 16 times fewer than SAIL's layer (109,109,250). SigLIP's sigmoid loss with a learned temperature and bias (`configs/mlp.yaml`). Batch 4,096, 10,000 steps; the checkpoint with the best CC3M validation R@1 is kept. |

**How runs are compared.** CC3M validation: 13,443 held-out pairs, R@1 as the mean of both directions. COCO: Karpathy test, 5,000 photos and 25,000 captions, as in Result 1. One seed's 95% interval (bootstrap over photos) is about ±1.3 for photo → caption R@1 and ±0.9 for caption → photo; `results/ours/coco.json` has every interval, and R@5.

### 3.1 Before training: the frozen pair

COCO test, DINOv2-B CLS (768-d) against EmbeddingGemma (768-d), no layer:
- **Recall at chance:** photo → caption R@1 0.02% (1 of 5,000 photos) and caption → photo R@1 0.004% (1 of 25,000 captions), against 0.02% for chance.
- **Neighbourhoods already overlap:** mutual kNN@10 is 0.161 (chance 0.002), with CKA 0.480. Each space puts similar things together, but the two spaces' coordinates are unrelated.

### 3.2 Train the layer on all of CC3M (Exp 1, 3 seeds)

| Seed | CC3M validation R@1 | Best step (of 10,000) | COCO photo → caption R@1 | COCO caption → photo R@1 | COCO R@10 (photo → caption / caption → photo) |
|---|---|---|---|---|---|
| 0 | 32.92 | 3,500 | 34.94 | 27.03 | |
| 1 | 32.54 | 3,500 | 35.00 | 27.11 | |
| 2 | 33.04 | 3,500 | 35.58 | 26.84 | |
| **Mean** | **32.83** | | **35.17** | **27.00** | 73.91 / 65.40 |

- **From chance to useful:** COCO R@1 rises from 0.02% / 0.004% to 35.17% / 27.00%. SAIL reaches 54.22 / 42.73 with larger encoders, a 16× larger layer and 8× more data (Result 1).
- **It overfits after step 3,500.** In seed 0, validation R@1 falls from 32.92 at step 3,500 to 30.86 at step 9,999. Over the same span validation loss rises from 3.530 to 3.988 and training loss falls from 2.534 to 1.802. One pass over CC3M is about 709 steps (2,905,954 / 4,096), so the best checkpoint has seen the data about 5 times.

### 3.3 Which captions? (Exp 2, 3 seeds each)

> **Model-written captions are the biggest single gain:** +8.98 points of COCO R@1 when InstructBLIP captions are added to the web captions.

All three runs train on the 2,823,019 pairs (97.1% of CC3M) that have an InstructBLIP caption from DreamLIP. With "both", each photo draws one of its two captions at random for every batch.

| Captions | CC3M validation R@1, 3 seeds | Best steps | COCO R@1, mean of 3 seeds (photo → caption / caption → photo) | COCO R@10 |
|---|---|---|---|---|
| Original (web alt-text) | 32.83, 32.46, 32.83 (mean 32.70) | 4,000, 5,500, 4,000 | 34.59 / 26.61 | 73.53 / 65.00 |
| InstructBLIP only | 23.94, 23.94, 24.26 (mean 24.05) | 2,500, 2,000, 2,500 | 42.16 / 35.37 | 80.02 / 73.50 |
| Both | 33.63, 33.58, 33.94 (mean 33.72) | 9,500, 7,500, 8,500 | 44.15 / 35.51 | 81.51 / 74.41 |

- **Model-written captions help on COCO.** InstructBLIP captions alone raise COCO by 7.57 points photo → caption and 8.76 caption → photo (42.16 / 35.37 against 34.59 / 26.61). They lower CC3M validation (24.05 against 32.70), whose captions are web alt-text. Using both raises validation too (33.72) and gives the best COCO score (44.15 / 35.51).
- **Spread:** seed-to-seed standard deviation on COCO is 0.17–0.68 points.
- **The best model by CC3M validation is `e2_both/seed2`** (33.94, step 8,500). Every judging test (Results 5 and 6) uses this one checkpoint, fixed in `align/judges.py`.

### 3.4 Which text encoder? (3 seeds each)

> **The smallest text tower aligns best:** EmbeddingGemma (308M) beats GTE-large (434M) by 3.95 points of COCO R@1 and Qwen3-Embedding (596M) by 3.52.

The image side, the layer and the data stay as in Exp 1; only the frozen text tower changes. Each makes its sentence feature as its own model card says.

| Text encoder (frozen) | Size | Sentence feature | Trained parameters | CC3M validation R@1, 3 seeds | COCO R@1 (mean) | COCO R@10 (mean) |
|---|---|---|---|---|---|---|
| **EmbeddingGemma** | 308M | mean of tokens, two linear layers, 768-d | 6,825,474 | 32.92, 32.54, 33.04 (mean **32.83**) | **35.17 / 27.00** | **73.91 / 65.40** |
| GTE-large-en-v1.5 (SAIL's text side) | 434M | first token, 1,024-d | 7,350,274 | 30.42, 30.32, 30.21 (mean 30.32) | 31.22 / 23.69 | 70.56 / 61.50 |
| Qwen3-Embedding-0.6B | 596M | last token (the end token), 1,024-d; prompt `Instruct: Retrieve semantically similar text.\nQuery:` | 7,350,274 | 29.26, 29.42, 29.65 (mean 29.44) | 31.65 / 23.37 | 70.27 / 61.37 |

- **The smallest text encoder aligns best.** GTE-large is 2.51 points below EmbeddingGemma on validation and 3.95 / 3.31 on COCO; Qwen3-Embedding, about twice EmbeddingGemma's size, is 3.39 below on validation and level with GTE on COCO.
- **The image side keeps the same knowledge whichever text encoder it was aligned to** (ImageNet linear probe 76.47–76.59, Result 4).

### 3.5 What else matters? (Exp 3, 3 seeds each)

> **Hardly.** Batch size, run length and the size of the shared space move COCO R@1 by at most 1.73 points; seeds alone move CC3M validation by 0.13–0.26.

One change against Exp 1 per row.

| Run | CC3M validation R@1 (mean of 3) | Against Exp 1 | COCO R@1 (mean of 3) | COCO R@10 (mean of 3) |
|---|---|---|---|---|
| **Exp 1** (batch 4,096, 10,000 steps, shared space 512-d) | **32.83** | | **35.17 / 27.00** | 73.91 / 65.40 |
| Batch 1,024 | 31.88 | −0.95 | 33.44 / 26.62 | 72.76 / 65.13 |
| Batch 16,384 | 32.96 | +0.13 | 36.27 / 27.03 | 74.09 / 64.85 |
| 3,000 steps instead of 10,000 | 33.34 | +0.51 | 35.57 / 27.16 | 74.23 / 65.63 |
| Shared space 256-d | 32.30 | −0.53 | 34.87 / 27.07 | 73.33 / 65.16 |
| Shared space 1,024-d | 32.67 | −0.16 | 34.89 / 27.33 | 73.30 / 65.40 |

- **The recipe barely matters.** Seeds move validation by 0.13–0.26 (standard deviation per run). Batch size, run length and the size of the shared space move validation by at most 0.95 and COCO photo → caption R@1 by at most 1.73 (batch 1,024); caption → photo by at most 0.38.

### 3.6 Can you clean the data? (3 seeds each)

> **Yes: half the pairs, chosen by our own model, keep almost everything.** With both caption sets, the cleaned half scores 43.53 against 44.15 for all the data; a random half of the same size drops to 41.43.

**Cleaning** (`scripts/clean_cc3m.py`):
1. One pair per caption (lower case; punctuation and spacing ignored): 2,905,954 → 2,024,968.
2. Drop near-duplicate photos (PCA-256 cosine above 0.95): → 1,905,997.
3. Drop the 20% our own model scores worst, each half scored by a model trained on the other half: → 1,524,795 (52.5% of CC3M).

**The random control** draws 1,524,795 pairs from all of CC3M. It shares 800,584 pairs with the cleaned set, as two independent draws of that size would (expected about 800,089). With both caption sets, each subset keeps its pairs that have an InstructBLIP caption: 1,496,596 cleaned, 1,481,465 random.

| Training pairs | Pairs | CC3M validation R@1 (mean of 3) | COCO R@1 (mean of 3) | COCO R@10 (mean of 3) |
|---|---|---|---|---|
| All, original captions (Exp 1) | 2,905,954 | 32.83 | 35.17 / 27.00 | 73.91 / 65.40 |
| Cleaned, original captions | 1,524,795 | 31.55 | 36.02 / 27.88 | 74.50 / 66.35 |
| Random, original captions | 1,524,795 | 30.30 | 32.67 / 25.56 | 71.55 / 63.64 |
| All, both caption sets (Exp 2) | 2,823,019 | 33.72 | 44.15 / 35.51 | 81.51 / 74.41 |
| Cleaned, both caption sets | 1,496,596 | 32.07 | 43.53 / 35.05 | 81.23 / 73.92 |
| Random, both caption sets | 1,481,465 | 31.38 | 41.43 / 33.45 | 79.61 / 72.72 |

- **Cleaning keeps what the data gives.** With original captions, the cleaned half is level with all the data on COCO (36.02 / 27.88 against 35.17 / 27.00), while a random half loses 2.50 / 1.44. With both caption sets, the cleaned half keeps all but 0.62 / 0.46 of the full data's score, the random half loses 2.72 / 2.06.
- **Validation favours the full data,** because CC3M validation is uncleaned web alt-text like the pairs that cleaning drops.

### 3.7 More data or a bigger layer? (seed 0 each)

> **More data.** 10% → 100% of CC3M adds 8.06 points of COCO R@1 and has not levelled off. A 64 times wider layer gains 5.04 on CC3M validation but nothing that carries over: on COCO every width lands within 1.82 points.

**Data:** nested random subsets of CC3M (the 10% are inside the 25%, inside the 50%), original captions, everything else as Exp 1.

| Share of CC3M | Pairs | Best step | CC3M validation R@1 | COCO R@1 | COCO R@10 |
|---|---|---|---|---|---|
| 10% | 290,595 | 500 | 23.40 | 26.88 / 20.98 | 65.66 / 57.28 |
| 25% | 726,488 | 1,000 | 27.48 | 31.00 / 23.33 | 69.14 / 60.42 |
| 50% | 1,452,977 | 1,500 | 29.78 | 32.28 / 24.12 | 71.08 / 62.38 |
| 100% (Exp 1, seed 0) | 2,905,954 | 3,500 | 32.92 | 34.94 / 27.03 | |

**Layer width:** the hidden width of each MLP, everything else as Exp 1. Trained parameters are 3,330 × width + 5,634.

| Hidden width | Trained parameters | Best step | CC3M validation R@1 | COCO R@1 | COCO R@10 |
|---|---|---|---|---|---|
| 512 | 1,710,594 | 9,999 (the last) | 30.31 | 34.54 / 26.88 | 73.52 / 64.92 |
| 1,024 | 3,415,554 | 5,500 | 31.99 | 34.06 / 26.37 | 72.72 / 65.16 |
| 2,048 (Exp 1, seed 0) | 6,825,474 | 3,500 | 32.92 | 34.94 / 27.03 | |
| 8,192 | 27,284,994 | 3,500 | 33.92 | 34.18 / 26.54 | 73.74 / 64.32 |
| 32,768 (SAIL's layer has 109,109,250) | 109,123,074 | 2,000 | 35.35 | 35.88 / 28.04 | 74.50 / 65.86 |

- **More data helps, and has not levelled off:** each step (10 → 25 → 50 → 100%) adds 2.30–4.08 points of validation R@1, and 10% → 100% adds 8.06 / 6.05 on COCO.
- **A bigger layer mostly learns CC3M itself.** 64 times the width (512 → 32,768) adds 5.04 points on CC3M validation, but on COCO every width lands within 1.82 points photo → caption (34.06–35.88) and 1.67 caption → photo. The widest layer memorises CC3M fast: its validation R@1 peaks at step 2,000 and is down to 31.34 at the last step, while training loss keeps falling (0.2068 at step 9,950).

![COCO R@1 for every run](figures/runs.png)

*Figure to be remade.* Bars: mean over seeds; dots: each seed. Dashed: SAIL (Result 1).

<details><summary>Recreate</summary>

```bash
python scripts/cache_cc3m.py                     # DINOv2-B over every CC3M photo, once  -> results/features/cc3m/
python scripts/cache_cc3m.py --split validation
python scripts/dreamlip_captions.py              # DreamLIP's captions                     -> results/captions/dreamlip_short.tsv
python scripts/prepare_data.py --captions original ib   # pack, and EmbeddingGemma over the captions -> data/cc3m_features/
python scripts/prepare_data.py --text_encoder gte-large        # the other text towers (3.4)
python scripts/prepare_data.py --text_encoder qwen3-embedding
python scripts/clean_cc3m.py                     # the cleaned and random subsets (3.6)
python scripts/experiments.py list               # every training command
python scripts/experiments.py run e2_both        # one run, all its seeds (e1_baseline, t_gte, e3_cleaned_both, b_width8192, ...)
python scripts/ours_coco.py                      # COCO for the frozen pair and every run -> results/ours/coco.json, figures/runs.png
```

</details>

<details><summary>Clean scripts checked (Dec 29)</summary>

- **Caching:** one CC3M shard (`cc3m-validation-0000`, 840 photos) re-downloaded and re-encoded with `scripts/cache_cc3m.py`: features bit-identical to the cached piece, same keys and captions.
- **DreamLIP captions:** `scripts/dreamlip_captions.py` writes `dreamlip_short.tsv` byte-identical to the one used; 2,823,019 of our 2,905,954 photos (97.15%) have DreamLIP captions.
- **Training:** for the 19 runs of Dec 28, `scripts/experiments.py` resolves to exactly the config saved with the run (`out/<run>/seed<n>/config.yaml`). The only difference is `train.overwrite`, set when three runs were redone, which does not change training. `rows_ib.npy` (2,823,019 rows) is reproduced exactly. The runs of Dec 29 (3.4–3.7, and seeds 1 and 2 of Exp 3) were trained with the clean scripts.
- **COCO:** `scripts/ours_coco.py` reproduces the best step, CC3M validation R@1 and COCO R@1 of all 19 checkpoints of Dec 28, and the frozen pair's recall, mutual kNN (0.1611) and CKA (0.4800). Our towers re-encoded on a sample (every 50th photo and its captions): lowest cosine 0.999997 for photos, 0.9999998 for captions. Its rerun on Dec 29 with every new checkpoint gave the same values again for the old ones.
- **Cleaning:** rerun in full with the two saved half-models: `rows_clean.npy`, `rows_random.npy` and both halves are byte-identical, and so is every count (2,024,968 → 1,905,997 → 1,524,795; 800,584 pairs shared with the control).
- **Corrected:**
  - **Before training, caption → photo R@1** is 0.004% (1 of 25,000 captions), not 0.00% (0 of 25,000). The stored value had been rounded to 0.00.
  - **Exp 1's mean caption → photo R@1** is 27.00, not 26.99. The seeds are 27.032, 27.112 and 26.844; 26.99 came from averaging their rounded values.
  - **The 25% subset** has 726,488 pairs, not 726,489.
- **CC3M validation ties:** the logged validation values (and the choice of best step) count ties between word-for-word repeated captions as hits; 231 of the 13,443 validation pairs have such a caption. Counted as misses, validation is 0.08–0.19 lower per run, and `e2_both/seed2` stays the best (33.75).

</details>

<details><summary>Files</summary>

Scripts: `scripts/{cache_cc3m,dreamlip_captions,prepare_data,clean_cc3m,experiments,train,ours_coco}.py`; config: `configs/mlp.yaml`; package: `align/` (training), `align/encoders/` (the towers), `align/evaluation/similarity.py`. Results: `out/<run>/seed<n>/`, `results/ours/coco.json`, `results/cleaning/stats.json`.

</details>

> **The catch.** Data and width are one seed each. Everything here is one image backbone (DINOv2-B) and one dataset (CC3M); SAIL, with larger encoders, a 16× larger layer and 8× more data, is still 10 points ahead (54.22 against 44.15).

---

## 4. What does alignment cost, and what does it buy?

> **It costs a little of what each side knows alone** (ImageNet probe −1.50 for SAIL, −4.42 for ours) **and buys everything that needs the two sides to agree:** zero-shot ImageNet goes from 0.09% to 40.28%.

**Claim.** Alignment slightly weakens what a probe can read from each modality on its own. It strongly improves everything that needs the two modalities to agree: naming classes from text, agreeing with people on caption quality, and having the same neighbours.

**Models.** SAIL (Result 1), and ours: Exp 1 and Exp 2 "both" (3 seeds each, Result 3), and the two other text towers (3.4, 3 seeds each). "No layer" is the frozen pair without any layer.

### 4.1 Cost: what a probe can read from one modality

**ImageNet-1k linear probe** (top-1): trained on 130,732 train images (about 10%), tested on all 50,000 validation images. Its L2 penalty is chosen on the last 10% of the training images (all 1,000 classes present) from 1e-6 to 1e-1. 95% intervals: bootstrap over the validation images.

| | Raw image features | After the layer (seeds 0 / 1 / 2) | Mean |
|---|---|---|---|
| SAIL (DINOv2-L) | 83.27 (82.96–83.60) | 81.77 (81.44–82.12) | 81.77 |
| Ours, Exp 1 (DINOv2-B) | 81.01 (80.67–81.37) | 76.44 / 76.68 / 76.66 | 76.59 |
| Ours, Exp 2 both | 81.01 | 77.18 / 77.32 / 77.30 | 77.27 |
| Ours, text tower GTE-large | 81.01 | 76.43 / 76.57 / 76.76 | 76.59 |
| Ours, text tower Qwen3-Embedding | 81.01 | 76.37 / 76.56 / 76.48 | 76.47 |

- **The cost:** our layer costs 4.42 points (Exp 1), and SAIL's costs 1.50. Each of our intervals is about ±0.4.
- **The text tower doesn't change it:** what the image side keeps is the same whichever text tower it was aligned to (76.47–76.59).

**COCO topic and 80-object probes** (11 topics, chance 17.06 by always answering the commonest; 80-object mAP, chance 3.58). Trained on Karpathy val, tested on Karpathy test. From the layer's own input to its output:

| | Photos: topic | Photos: 80-object mAP | Captions: topic | Captions: 80-object mAP |
|---|---|---|---|---|
| Ours, Exp 1 (3 seeds) | 80.65 → 78.26–78.70 | 74.76 → 72.36–72.52 | 77.38 → 76.03–76.19 | 71.25 → 69.95–70.14 |
| SAIL | 80.61 → 80.20 | 77.09 → 77.45 | 76.37 → 75.40 | 69.93 → 69.10 |

- **Small costs:** at most 2.40 points for ours (photo 80-object mAP, 74.76 → 72.36) and under 1 point for SAIL. One topic interval is about ±1.1 for photos and ±0.9 for captions.
- **Fair input:** the "before" is the layer's actual input (CLS + patch mean for photos), not the CLS token alone.

### 4.2 Benefit: everything that needs the two modalities to agree

| | No layer | Ours, Exp 1 (mean of 3) | Ours, Exp 2 both (mean of 3) | SAIL | Chance or reference |
|---|---|---|---|---|---|
| ImageNet zero-shot top-1 ("a photo of a {class}.") | 0.09 (ours) / 0.15 (SAIL's pair) | 40.28 | 41.90 | 59.66 | chance 0.10 |
| Polaris: Kendall τ-c with human ratings | −0.017 (ours) / 0.008 (SAIL's pair) | 0.494 | 0.520 | 0.523 | CLIP ViT-B/32 0.535 |
| Mutual kNN@10, Platonic test (1,024 Wikipedia pairs) | 0.137 (ours) / 0.131 (SAIL's pair) | 0.162 | 0.151 | 0.182 | chance 0.010; the paper's DINOv2-L × BLOOMZ-560M, best layers: 0.106 |
| COCO probe trained on captions, tested on photos | 18.24 (ours) / 15.38 (SAIL's pair) | 68.68–70.55 | | 77.55 | commonest topic 17.06 |
| Mutual kNN@10, COCO (5,000 photos, first caption) | 0.161 (ours) / 0.149 (SAIL's pair) | 0.200 | | 0.239 | chance 0.002 |

- **Model-written captions raise agreement with people:** τ-c goes from 0.494 to 0.520; for reference, SAIL's is 0.523.
- **Platonic:** the layer raises neighbourhood overlap from 0.137 to 0.162. The model-written captions, which help retrieval and Polaris, lower it (0.151). The best of our runs on this test is the cleaned one (0.179, seed 0).
- **SAIL's zero-shot:** our 59.66 uses one prompt; SAIL reports 65.4, prompts not checked.
- **The last two rows, checked with the clean script** (`scripts/coco_probes.py`, Dec 30): the no-layer probes and every mutual kNN@10 and CKA value come out exactly as before. The probes on the trained layer move by up to 0.52 points (SAIL 77.55 → 78.07; ours 68.26–70.79), because the probe's solver stops at slightly different points of a flat optimum; that is within their 95% intervals (about ±1.1). The table keeps the first run.

**By text tower** (mean of 3 seeds; no-layer values in brackets):

| Text tower | ImageNet zero-shot | Polaris τ-c | Mutual kNN@10, Platonic test |
|---|---|---|---|
| EmbeddingGemma (Exp 1) | 40.28 | 0.4942 | 0.1616 (0.1366) |
| GTE-large | 38.17 | 0.4986 | 0.1443 (0.1302) |
| Qwen3-Embedding | 37.16 | 0.4963 | 0.1337 (0.1000) |

- **Agreement with people barely depends on the text tower** (0.4942–0.4986), while retrieval does (Result 3.4): EmbeddingGemma is 2.11–3.12 points ahead on zero-shot and 3.52–3.95 on COCO photo → caption, and slightly last on Polaris.

<details><summary>How it was verified</summary>

- **ImageNet (Dec 28):** rerun with the L2 grid widened from 1e-6–1e-3 to 1e-6–1e-1, because 1e-3 had been the top of the old grid. No probe picked a larger penalty, and every value reproduced exactly. The holdout covers all 1,000 classes (3–23 images each). **Dec 29:** the clean script (`scripts/imagenet.py`) gives every value of Dec 28 again, for SAIL and all 19 checkpoints, and adds the intervals.
- **Polaris (Dec 28):** recomputed independently (scipy Kendall τ) from the cached features; all 14 values match to four decimals. 26,122 pairs, 2,738 images; human ratings take 5 values from 0 to 1. **Dec 29:** the clean script (`scripts/polaris.py`) gives every value again, the no-layer pairs, SAIL and CLIP included.
- **COCO probes (Dec 29):** the clean script (`scripts/coco_probes.py`) gives every value in the table. Probe penalties are chosen on part of Karpathy val, never on test.
- **Platonic (Dec 28):** re-encoded the 1,024 pairs independently in float32 on the CPU (the original run used float16 on the GPU), with our own mutual kNN and the paper's 95th-percentile clipping. Every recomputed value is within 0.0008 of the stored one (e.g. SAIL 0.1816 against 0.1821; ours, Exp 1 seed 0, 0.1644 against 0.1636), and the ordering of all runs is the same. The tables quote the stored values; treat their third decimal as ±0.001. The paper's multi-layer DINOv2 × BLOOMZ search was not rerun. **Dec 30:** the clean script (`scripts/platonic.py`) gives every value again.

*Figures to be made.*

</details>

<details><summary>Recreate</summary>

```bash
python scripts/imagenet.py cache                           # DINOv2-B and -L over ImageNet, once
python scripts/imagenet.py score sail                      # -> results/imagenet/sail.json
python scripts/imagenet.py score ours out/*/seed*/best.pt  # -> results/imagenet/ours.json
python scripts/polaris.py cache                            # the Polaris test split, every tower once
python scripts/polaris.py score out/*/seed*/best.pt        # -> results/polaris/scores.json
python scripts/platonic.py out/*/seed*/best.pt             # -> results/platonic/scores.json
python scripts/coco_probes.py out/e1_baseline/seed*/best.pt out/e2_both/seed2/best.pt   # -> results/coco_probes.json
```

</details>

<details><summary>Files</summary>

Scripts: `scripts/{imagenet,polaris,platonic,coco_probes}.py`; package: `align/evaluation/{probes,similarity,bootstrap}.py`. Results: `results/{imagenet,polaris,platonic}/`, `results/coco_probes.json`.

</details>

> **The catch.** Agreement with people barely depends on the text tower (0.4942–0.4986), while retrieval does (3.4). And SAIL reports 65.4 zero-shot with its own prompts; our 59.66 uses one prompt.

---

## 5. What is it good for? Does the image show what its text says?

> **Checking images against text.** An aligned model catches a swapped object 90.82–93.25% of the time, but a wrong count, position or word order only 53.64–79.23% (50% is a coin flip). **It is not a realism score:** every judge scores generated images above real photos.

**Claim.** An aligned model can check whether an image shows what its text says: whether a generated image follows its prompt, or whether a real photo contains what its caption claims. It checks *what* is there well: a swapped object is caught 90.82–93.25% of the time. It checks *how many*, *where* and *who does what to whom* much less reliably, at 53.64–79.23% where 50% is a coin flip (Result 6). It does not tell real images from generated ones; if anything it scores generated images higher.

### Does the image show what its text says?

**Setup.**
- **Agreement with people:** the Polaris test (Wada et al., CVPR 2024) has 26,122 pairs of a real photo and a candidate caption, written by people or by ten captioning models, each with a human rating. The photos stay real; the captions vary. Agreement is Kendall τ-c between the model's image-caption cosine and the human rating.
- **Mismatched text:** each COCO Karpathy test photo is scored against its true caption and a changed one (Result 6). The score is the % of photos closer to the true caption; 50 is a coin flip.

**Result.**
- **The score ranks captions the way people do.** Polaris τ-c: ours 0.520 (Exp 2 both, mean of 3 seeds), SAIL 0.523, CLIP ViT-B/32 0.535. With no layer: −0.017 (our pair) and 0.008 (SAIL's pair).
- **It catches the wrong object** (ours / SAIL / SigLIP B/16): one object swapped ("a dog" → "a cat") 90.82 / 93.25 / 91.91.
- **It is much less reliable on actions, how many, where and who does what:**
  - Verb or state swapped ("sitting" → "standing"): 73.98 / 78.56 / 69.15.
  - Number changed by one: 63.85 / 72.56 / 79.23.
  - Position swapped ("on top of" → "under"): 59.54 / 64.73 / 53.64.
  - Two nouns swap places ("a man riding a horse" → "a horse riding a man"): 63.55 / 74.28 / 57.22.
  - Negation: worse than a coin flip, see Result 6.
- **Words in the image:** pasting the wrong object's name onto the photo fools SigLIP (92.30 → 18.10) but not ours or SAIL (91.40 → 89.70 and 94.20 → 93.40); DINOv2 doesn't read words.
- **Not tested:** headlines that don't describe the photo (clickbait). Every test here uses captions that describe the image.

### Filtering training data

Our own model scored CC3M. Training on the pairs it kept beats training on an equally large random subset, and is level with training on all the data (Result 3.6). COCO R@1 is 36.02 / 27.88 for the cleaned 1,524,795 pairs, 32.67 / 25.56 for a random 1,524,795, and 35.17 / 27.00 for all 2,905,954 (means of 3 seeds). Each half of CC3M was scored by a model that never trained on it.

### Judging generated images

**Setup.**
- **Prompts:** 1,000 COCO test captions, one per photo, from `scripts/sample_prompts.py --scale 1000`. The first 250 are spread evenly over 12 topic groups and come from openly licensed photos; the other 750 are drawn from all 5,000 test photos with a second seed.
- **Generators:** FLUX.2 klein 4B (4 steps, guidance 1.0) and Qwen-Image 2.1 Turbo (its 8-step schedule), at 512 × 512, with 4-bit weights and one fixed seed per image.
- **Judges:** our best model by CC3M validation (`e2_both/seed2`, the same model in every judging test), our towers with no layer, SAIL, CLIP ViT-B/32 and SigLIP B/16.
- **Reference:** the real COCO photos of the same captions.
- **Measure:** R@1, photo → prompt and prompt → photo. With 1,000 images a match is harder to find than with 250, so the table gives the exact average over every collection of 250 images that holds the right one (chance 0.4). The plain 1,000-way R@1 (chance 0.1) is in `results/judging/generated_1000.json`.

| Judge | Real COCO photo | FLUX.2 klein | Qwen-Image 2.1 |
|---|---|---|---|
| Ours | 73.07 / 74.42 | 91.20 / 91.82 | 87.39 / 86.85 |
| SAIL | 76.78 / 78.96 | 92.41 / 93.59 | 87.95 / 88.10 |
| CLIP ViT-B/32 | 72.19 / 68.99 | 88.99 / 86.51 | 83.83 / 80.53 |
| SigLIP B/16 | 82.52 / 81.98 | 94.38 / 94.26 | 89.70 / 89.06 |
| No layer (ours) | 0.39 / 0.38 | 0.26 / 0.35 | 0.27 / 0.27 |

- **Every judge finds a generated image's prompt more easily than a real photo's caption.** A likely reason, not tested: a generated image is drawn from the caption itself, while a real caption describes only part of its photo.
- **Not a realism score.** Every judge also gives a generated image a higher mean cosine with its prompt than a real photo with its caption (real / Qwen / FLUX): ours 0.2563 / 0.2867 / 0.3032, SAIL 0.3147 / 0.3635 / 0.3937, CLIP 0.3042 / 0.3176 / 0.3207, SigLIP 0.1140 / 0.1259 / 0.1407. Read each judge on its own: every judge has its own cosine scale (SigLIP's especially), so these cosines cannot be compared across judges; only the order within one judge counts. A filter that keeps the highest scores prefers generated images over real ones.
- **Generators:** every judge puts FLUX above Qwen, by 3.81 (ours) to 5.16 (CLIP) points photo → prompt.
- **How to read it:** this measures whether an image matches its prompt better than the other images do. It doesn't measure image quality.

![Generated images: R@1 per judge](figures/generated_1000.png)

### Judging edited photos

**Setup.**
- **Edits:** 1,000 edits of real photos: 600 object swaps and 400 colour swaps (`scripts/sample_prompts.py --scale 1000`). The instruction is "Edit this photo so that it matches: <new caption>". FLUX runs at 512 px, Qwen at 448 px (512 px doesn't fit in 8 GB). Count and position edits are in Result 6.
- **"Edit happened":** the edited photo is closer to the new caption than to the old one. In brackets is the same test on the **unedited** photo, which should be low.

| Judge | FLUX object | FLUX colour | Qwen object | Qwen colour |
|---|---|---|---|---|
| Ours | 35.67 (5.50) | 73.00 (22.50) | 33.83 (5.50) | 63.50 (22.50) |
| SAIL | 35.33 (4.33) | 75.00 (22.25) | 31.50 (4.33) | 64.00 (22.25) |
| SigLIP B/16 | 41.83 (5.50) | 94.50 (8.75) | 36.33 (5.50) | 75.50 (8.75) |
| CLIP ViT-B/32 | 40.67 (7.83) | 89.00 (12.75) | 35.50 (7.83) | 70.75 (12.75) |
| No layer (ours) | 49.67 (48.67) | 51.00 (54.50) | 50.67 (48.67) | 54.00 (54.50) |

- **Every aligned judge separates real edits from no edit.** The gap between edited and unedited is 27.17–36.33 points for object swaps and 41.00–85.75 for colour swaps. Without a layer, both are coin flips.
- **The editors often don't make the object swap.** Only 31.50–41.83% of object edits register with any judge, and the examples show many photos left unchanged.
- **Colour edits are where the judges differ most:** SigLIP and CLIP register 89.00–94.50% of FLUX's colour edits, ours and SAIL 73.00–75.00%. The frozen-and-aligned models bind colours worse (Result 6).
- **Similarity to the original photo** (DINOv2-B, 1 = identical): FLUX 0.783 for object edits and 0.845 for colour edits; Qwen 0.802 and 0.880.

![Edited photos: edited against unedited, per judge](figures/edits_1000.png)

<details><summary>Recreate</summary>

```bash
python scripts/sample_prompts.py --scale 1000                   # -> data/samples/{generation,edits}_1000.json
python scripts/generate.py images flux --scale 1000             # 1,000 images each -> data/generated/<model>/
python scripts/generate.py images qwen --scale 1000
python scripts/generate.py edits flux --scale 1000              # 1,000 edits each -> data/edited/<model>/
python scripts/generate.py edits qwen --size 448 --scale 1000
python scripts/judge_images.py --scale 1000                     # -> results/judging/{generated,edits}_1000.json, both figures
```
Without `--scale 1000`, the same commands make and judge the first 250 prompts and 170 edits.

</details>

<details><summary>How it was checked</summary>

- **Samples:** `scripts/sample_prompts.py` writes `generation.json` and `edits.json` byte-identical to the ones used. The 1,000 sample keeps the 250 sample as its first part.
- **Generation:** one image and one edit per model, remade with `scripts/generate.py --only` (photo 1003, edit 1581), are pixel-identical to the stored files. One FLUX edit run ran out of GPU memory at 989 of 1,000 (another job was on the GPU); the last 11 were made alone afterwards, and nothing was overwritten.
- **The 250 sample (Dec 28) agrees within its noise:** for example, ours on real photos was 70.0 / 73.2 among the 250, and is 73.07 / 74.42 averaged over collections of 250 from the 1,000. One claim did not survive: with 250 prompts the FLUX-over-Qwen gap looked largest for ours (10.8 points) and smallest for SigLIP (3.2). With 1,000 they are close (3.81–5.16), and ours is the smallest.
- **Two scripts, one answer:** `scripts/failures.py` scores the same 1,000 edits from its own encoding and gives the same values, except one SAIL cell (FLUX colour, 74.75 against 75.00: one edit of 400). SAIL's float16 text tower gives slightly different numbers in different batches.
- **Ties:** two of the prompts are word-for-word the same ("A man riding skis down a snow covered slope.", photos 2445 and 2311). Every judge encodes each distinct text once (`align/judges.py`), so the two share one embedding, and ties count as misses.

</details>

<details><summary>Files</summary>

Scripts: `scripts/{sample_prompts,generate,judge_images}.py`; package: `align/judges.py`. Results: `results/judging/{generated,edits}_1000.json`, and every judge's embedding of every image and text in `results/judging/raw_1000/`. Images: `data/{generated,edited}/`. The 250 run is kept: `results/judging/{generated,edits}.json`.

</details>

> **The catch.** Every test here uses captions that describe the image; headlines that don't (clickbait) were not tested. And this measures whether an image matches its text better than the others, not image quality.

---

## 6. Where does it break?

> **All three aligners read a caption largely as a bag of objects.** Swapping two nouns, changing a number or a position is close to a coin flip for ours, SAIL and SigLIP alike. **And "no" is mostly ignored:** "there is no dog in this photo" still picks the photo of a dog.

**Claim.** All three aligners see objects well but read a caption largely as a bag of objects. Swapping two words, changing a number or a position is close to a coin flip for all of them, and "no" is mostly ignored. Each also has faults of its own:
- **SigLIP**, whose two encoders were trained together, is fooled by text pasted into a photo and ignores text past 64 tokens.
- **The frozen-and-aligned models** (ours and SAIL) are immune to pasted text, but count and bind colours worse.

### Changed captions

**Setup.**
- **Judges:** ours (`e2_both/seed2`); SAIL; SigLIP B/16 (`google/siglip-base-patch16-224`), a model trained end to end at about our size.
- **Test:** COCO Karpathy test, one test per photo and change: the first of its 5 captions that the change applies to. Changes are made by fixed rules (`align/data/changes.py`), with seed 0.
- **Measure:** % of photos closer to the true caption than to the changed one (50 = coin flip; a tie counts as a miss).
- **Text only:** Qwen2.5-1.5B-Instruct picks whichever caption has the higher mean log-probability per token, without seeing the photo.

| Change | Photos | Ours | SAIL | SigLIP | Text only |
|---|---|---|---|---|---|
| One object swapped ("a dog" → "a cat") | 4,279 | 90.82 | 93.25 | 91.91 | 79.20 |
| Two nouns swap places ("a man riding a horse" → "a horse riding a man") | 4,472 | 63.55 | 74.28 | 57.22 | 95.75 |
| All words shuffled | 5,000 | 58.44 | 73.40 | 69.54 | 100.00 |
| Verb or state swapped ("sitting" → "standing") | 3,867 | 73.98 | 78.56 | 69.15 | 84.69 |
| Two colours swap places | 302 | 57.28 | 64.24 | 76.49 | 70.86 |
| Number changed by one ("two" → "three") | 1,170 | 63.85 | 72.56 | 79.23 | 82.56 |
| Position swapped ("on top of" → "under") | 2,118 | 59.54 | 64.73 | 53.64 | 77.05 |
| Negation: "There is no <absent object>" against "There is no <object in the photo>" | 4,952 | 52.14 | 46.71 | 33.24 | 13.71 |

- **Objects are seen;** word order and position are near chance.
- **SigLIP counts and binds colours best** (79.23 and 76.49), but is the worst on swapped nouns (57.22).
- **Watch out, the tests leak through the text:** the text-only model beats all three judges on most tests. Our changed captions are often odd sentences, so these tests show whether a judge sees the change; they are not a benchmark like SugarCrepe. The one test the text-only model fails is negation (13.71), where both captions read equally well.

**Is the fault in the frozen text tower?** Cosine between the true and changed caption, our text tower alone (EmbeddingGemma) → after our layer:
- **Swapped nouns:** 0.954 → 0.908.
- **Shuffled words:** 0.939 → 0.839.
- **Changed number:** 0.941 → 0.953.
- **Swapped colours:** 0.983 → 0.965.

Our layer pulls word-order changes apart but pushes number changes closer together, and colour swaps stay the closest pair. Those are our two weakest tests. Cosines compare only within one space: an average pair of different captions has cosine 0.192 in ours, 0.134 in SAIL and 0.461 in SigLIP. So SigLIP's 0.461 is not "more similar" than ours: it is a different scale.

### Does it understand "no"?

The negation row above mixes two things: the object named, and the word "no". This test pulls them apart.

**Setup.**
- **Photos:** the 4,952 COCO test photos with at least one labelled object. For each, the object that covers most of the photo (present) and a random COCO object that is neither labelled in the photo nor named in any of its 5 captions (absent).
- **Judges:** ours, SAIL, SigLIP B/16 and CLIP ViT-B/32. Each test is a true and a false caption, scored as above; 95% intervals by bootstrap over photos.

| Test | True caption | False caption | Ours | SAIL | SigLIP | CLIP | Text only |
|---|---|---|---|---|---|---|---|
| Control, no negation | a photo of a dog. | a photo of a giraffe. | 96.34 | 85.10 | 94.75 | 97.48 | 67.18 |
| Present object: affirmed or denied | a photo of a dog. | a photo with no dog. | 73.40 | 64.48 | 41.28 | 84.96 | 100.00 |
| Absent object: denied or affirmed | a photo with no giraffe. | a photo of a giraffe. | 88.41 | 76.33 | 98.45 | 68.98 | 0.00 |
| Which object is denied ("with no") | a photo with no giraffe. | a photo with no dog. | 15.93 | 24.68 | 19.89 | 12.96 | 35.24 |
| Which object is denied ("without") | a photo without a giraffe. | a photo without a dog. | 10.16 | 24.47 | 25.87 | 16.03 | 35.92 |
| Which object is denied ("there is no") | there is no giraffe in this photo. | there is no dog in this photo. | 10.62 | 23.20 | 14.22 | 7.09 | 39.62 |
| Which object is denied ("not a photo of") | this is not a photo of a giraffe. | this is not a photo of a dog. | 6.24 | 15.04 | 16.88 | 5.23 | 34.35 |
| Same words, present object first | a photo of a dog and no giraffe. | a photo of a giraffe and no dog. | 93.01 | 87.18 | 94.12 | 91.52 | 46.77 |
| Same words, present object last | a photo with no giraffe and a dog. | a photo with no dog and a giraffe. | 93.58 | 87.32 | 88.53 | 74.92 | 36.73 |
| After a real caption | <caption> There is no giraffe. | <caption> There is no dog. | 55.55 | 46.89 | 36.45 | 40.17 | 11.31 |
| A contradiction added | <caption> | <caption> There is no dog. | 61.35 | 75.81 | 48.08 | 70.56 | 20.11 |

(Examples for a photo of a dog with no giraffe in it.)

- **Naming the object wins.** When each caption names one object and denies it, every judge prefers the caption that names the object in the photo: "there is no dog in this photo" beats "there is no giraffe in this photo" for a photo of a dog. All four judges score 5.23–25.87%, far below a coin flip. They answer the opposite of the truth.
- **But "no" is not ignored altogether.** With the same words on both sides ("a dog and no giraffe" against "a giraffe and no dog"), all four judges pick the right one 74.92–94.12% of the time. A judge that only favoured the object named first would pass one order and fail the other; ours passes both (93.01 and 93.58). So "no" weakens the object that follows it, but does not turn it off.
- **A false "There is no <object in the photo>" is hardly noticed:** adding it to the photo's own caption is caught 48.08–75.81% of the time.
- **SigLIP likes "with no" in itself:** for a photo of a dog it prefers "a photo with no dog" over "a photo of a dog" (41.28), and "a photo with no giraffe" over "a photo of a giraffe" at 98.45.
- **The text-only model has no way in:** it prefers the plainer sentence whatever the photo shows (100.00 and 0.00 on the two mirror tests), so these tests can't be passed from the wording alone.
- **The negation row of the first table** uses the same template as "After a real caption", but a random present object and any absent one; here the present object is the largest and the absent one is named in none of the captions. Both are near or below chance (52.14 against 55.55 for ours).

**Search:** for each of the 74 COCO objects in at least 50 test photos, rank all 5,000 photos by "a photo of a <x>." and by "a photo with no <x>.". Of the 50 best photos, how many contain <x>? On average 3.82% of photos do.

| Query | Ours | SAIL | SigLIP | CLIP | Ideal |
|---|---|---|---|---|---|
| "a photo of a <x>." | 71.81 | 76.49 | 80.30 | 69.30 | 100 |
| "a photo with no <x>." | 56.00 | 61.59 | 67.65 | 62.22 | 0 |

Searching for "no <x>" mostly finds <x>.

**The text side:** cosine between "a photo of a <x>." and "a photo with no <x>.", against the cosine between "a photo of a <x>." and "a photo of a <y>." (another object):
- **Our text tower alone:** 0.793 against 0.726; after our layer: 0.739 against 0.434.
- **SAIL's text tower alone:** 0.773 against 0.697; after its layer: 0.556 against 0.312.
- **SigLIP:** 0.871 against 0.804. **CLIP:** 0.883 against 0.764.

In every space, "no dog" is closer to "a dog" than "a cat" is to "a dog". Put the other way: of the 80 "a photo of a <y>." captions, "a photo with no <x>." is closest to the one with its own object for 86.25% (CLIP) to 97.50% (SAIL, SigLIP) of the 80 objects; for ours, 98.75% with the text tower alone and 88.75% after the layer. The text side already files "no dog" under dog, and the layer keeps it there.

![Does the aligned model understand "no"?](figures/negation.png)

![Searching for "no <x>"](figures/negation_search.png)

### Checked against published benchmarks: SugarCrepe and Winoground

Our caption tests are made by fixed rules, and a text-only model passes many of them. Two published benchmarks avoid that, and other papers report on them. We are not trying to beat anything here; the question is whether the same picture holds.

**Setup.**
- **SugarCrepe** (Hsieh et al., NeurIPS 2023): 7,511 COCO photos with a true and a changed caption, written by a language model and filtered so that two text-only models (a plausibility model and a grammar model) score 50%. Seven kinds of change: replace an object, attribute or relation; swap two objects or two attributes; add an object or attribute that isn't there. Measure: % of items where the photo is closer to the true caption (chance 50%).
- **Winoground** (Thrush et al., CVPR 2022): 400 examples, each two photos and two captions with the same words in a different order ("an old person kisses a young person" / "a young person kisses an old person"). Text score: each photo prefers its own caption; image score: each caption prefers its own photo; group: both (chance 25 / 25 / 16.67).
- **Judges:** as above, plus CLIP ViT-B/32 and our towers with no layer. Ties count as misses; 95% intervals by bootstrap over items.

**Our pipeline reproduces the published numbers.** CLIP ViT-B/32 gives 90.80 / 80.46 / 69.49 / 61.63 / 64.11 / 77.06 / 69.51 on SugarCrepe's seven subsets, against 90.92 / 80.08 / 69.20 / 61.38 / 63.96 / 77.21 / 68.79 in the SugarCrepe paper (Table 6): every subset within 0.72 points. On Winoground it gives 30.75 / 11.00 / 9.00, against 30.75 / 10.50 / 8.00 in the Winoground paper (Table 3): the same text score, and 2 and 4 of the 400 examples apart on the others. The small differences most likely come from the image preprocessing: we run the Hugging Face version of the model; SugarCrepe ran OpenCLIP's.

**SugarCrepe** (% of items where the photo prefers the true caption):

| Change | Items | Ours | SAIL | SigLIP | CLIP ViT-B/32 | No layer | Text only |
|---|---|---|---|---|---|---|---|
| Replace an object | 1,652 | 92.62 | 93.95 | 95.46 | 90.80 | 55.39 | 47.46 |
| Replace an attribute | 788 | 76.90 | 80.33 | 86.93 | 80.46 | 51.02 | 59.90 |
| Replace a relation | 1,406 | 68.78 | 78.09 | 70.48 | 69.49 | 50.36 | 62.02 |
| Swap two objects | 245 | 58.37 | 63.27 | 60.00 | 61.63 | 48.57 | 62.86 |
| Swap two attributes | 666 | 61.71 | 63.51 | 71.47 | 64.11 | 47.00 | 69.22 |
| Add an object | 2,062 | 81.96 | 82.40 | 89.09 | 77.06 | 46.65 | 19.79 |
| Add an attribute | 692 | 77.02 | 73.27 | 83.67 | 69.51 | 53.76 | 72.54 |

**Winoground:**

| Judge | Text | Image | Group |
|---|---|---|---|
| Ours | 32.00 | 12.00 | 9.25 |
| SAIL | 34.00 | 14.00 | 8.75 |
| SigLIP B/16 | 33.00 | 13.00 | 10.25 |
| CLIP ViT-B/32 | 30.75 | 11.00 | 9.00 |
| No layer (ours) | 18.75 | 2.50 | 1.75 |
| Chance | 25.00 | 25.00 | 16.67 |

- **The same picture as our own tests.** Changing an object is caught well by every aligned judge (replace or add an object: 77.06–95.46). Swaps, where the words stay and only their order changes, are the weakest for all four (58.37–71.47).
- **Ours is level with CLIP ViT-B/32**, including its weaknesses. On SugarCrepe it is ahead on objects (add an object 81.96 against 77.06) and behind on attributes (replace an attribute 76.90 against 80.46), as in our colour tests. On Winoground: 32.00 / 12.00 / 9.25 against 30.75 / 11.00 / 9.00.
- **SigLIP is best on SugarCrepe** (highest on 5 of the 7 subsets); **SAIL on relations** (78.09).
- **Winoground is beyond all of them:** every aligned judge's group score is below chance (8.75–10.25 against 16.67). The intervals are about ±3, so the four can't be told apart.
- **A modern text-only model still finds a way into SugarCrepe.** SugarCrepe filtered its changes against two older text-only models, which score 50%. Our text-only model (Qwen2.5-1.5B-Instruct) passes "swap two attributes" 69.22% of the time without the photo, better than ours, SAIL or CLIP with it, and "add an attribute" 72.54%. On "add an object" it prefers the changed caption (19.79). So on the swaps, every judge is within a few points of reading the text alone (58.37–71.47 for the judges, 62.86 and 69.22 for the text only).

### Other faults

Ours / SAIL / SigLIP:
- **Text pasted into the photo** (1,000 photos, the swapped-in object's name in a white box): with the wrong object's name, 91.40 → 89.70 / 94.20 → 93.40 / **92.30 → 18.10**. A neutral word gives 89.80 / 93.40 / 90.20, so for ours and SAIL the small drop comes from the box covering part of the photo. DINOv2 doesn't read words.
- **Long captions** (5 captions joined, one object swapped, 4,279 photos):
  - Single sentence: 90.79 / 93.25 / 91.91.
  - Swap in the first sentence: 74.41 / 85.63 / 80.02.
  - Swap in the last sentence: 66.42 / 77.71 / **49.19**.
  - SigLIP truncates at 64 tokens, which cuts 47.28% of these captions; ours cuts 0.35% at 96 tokens.
- **Small objects** ("a photo of a <object>" against every absent COCO object, chance 50): objects under 0.5% of the photo score 76.70 / 70.81 / 81.21; objects over 25% score 95.79 / 87.86 / 96.32.
- **Crowded photos:** the same test drops from 97.05 / 92.10 / 96.14 with 1–2 labelled objects to 78.68 / 68.40 / 84.56 with more than 20.
- **Same two nouns in opposite order** (2,000 photo pairs, Winoground-style group score, chance 16.67): 64.05 / 70.00 / 74.35. This is easier than Winoground, because the rest of the two captions differs too.
- **Photos that look alike to a judge** (the 300 pairs each judge's image side finds most similar, scored with their own captions): random pairs are solved at 99.74 / 99.68 / 99.84. On their own look-alike pairs: ours 58.67, SAIL 59.67, SigLIP 67.50.
- **Edits that change a count or a position** (FLUX.2 klein; 46 count and 60 position edits): the edited photo is closer to the new caption 52.17% of the time for ours (count), but so is the unedited photo (47.83%). None of the judges separates these edits from no edit.

<details><summary>Recreate</summary>

```bash
python scripts/failures.py build --scale 1000                  # -> results/failures/tests_1000.json, data/failures/typo/
python scripts/failures.py encode ours --scale 1000            # -> results/failures/emb_1000/ours.pt (then sail, siglip)
python scripts/failures.py lm --scale 1000                     # -> results/failures/lm_1000.pt
python scripts/failures.py score --scale 1000                  # -> results/failures/scores_1000.json
python scripts/negation.py build                               # -> results/negation/tests.json
python scripts/negation.py encode ours                         # -> results/negation/emb/ours.pt (then sail, siglip, clip)
python scripts/negation.py lm
python scripts/negation.py score                               # -> results/negation/scores.json, both figures
python scripts/sugarcrepe.py encode ours                       # -> results/sugarcrepe/emb/ours.pt (then "no layer", sail, siglip, clip)
python scripts/sugarcrepe.py lm
python scripts/sugarcrepe.py score                             # -> results/sugarcrepe/scores.json
python scripts/winoground.py encode ours                       # -> results/winoground/emb/ours.pt (then "no layer", sail, siglip, clip)
python scripts/winoground.py score                             # -> results/winoground/scores.json
```

</details>

<details><summary>How it was checked</summary>

- **Dec 28:** every number of the first run was recomputed independently from the saved embeddings and test cases, with zero mismatches. That covered the caption tests, long captions and pasted text for all three judges; every text-only result; and small objects, crowds, word pairs, look-alike pairs, text cosines, the modality gap and the count and position edits.
- **Dec 30, the clean script at 1,000:** every test built from COCO is identical to the first run (`tests_1000.json` against `tests.json`). Ours and SigLIP give the same numbers to the last digit. SAIL moves by at most 0.09 points (shuffled words, 73.36 → 73.40), and the text-only model by at most 0.33 (swapped colours, 71.19 → 70.86): both run in reduced precision, and the batches differ when the generated images and edits are added. The table gives the 1,000 run.
- **The clean-up of the scripts** (`scripts/failures.py` and `scripts/negation.py` rewritten for reading, Dec 30): rebuilt from the saved embeddings, every test file, score file, raw file, pasted-text image and figure is byte-identical to before.

</details>

<details><summary>Files</summary>

Scripts: `scripts/{failures,negation,sugarcrepe,winoground}.py`; package: `align/data/changes.py` (the caption changes), `align/data/coco.py` (object labels), `align/judges.py` (the judges and the text-only check). Results: `results/failures/{tests,scores}_1000.json`, `emb_1000/`, `lm_1000.pt`, `raw_1000.pt`; `results/negation/{tests,scores}.json`, `emb/`, `lm.pt`; `results/sugarcrepe/scores.json`, `results/winoground/scores.json`. Benchmark data (not in git): `data/sugarcrepe/` (the seven test files of github.com/RAIVNLab/sugar-crepe), `data/winoground/` (facebook/winoground on Hugging Face, gated). Images: `data/failures/typo/`, `data/edited_f/` (the count and position edits).

</details>

> **The catch.** The text-only model beats all three judges on most tests, because our changed captions often read oddly. These tests show whether a judge sees a change; they are not a benchmark like SugarCrepe. Negation is the one it fails (13.71), where both captions read equally well.

---

## Takeaways

1. **One small trained layer is enough** to make a frozen image model and a frozen text model, trained apart, find each other: from chance to 54.22% R@1 for SAIL, and to 44.15% for ours on a laptop.
2. **Captions and data matter most.** Model-written captions add 8.98 points; more data keeps helping. The recipe barely matters, and a wider layer mostly memorises CC3M.
3. **Pick the text tower by alignment, not size:** the smallest one we tried, EmbeddingGemma, beat two larger ones by 3.5–4 points.
4. **Alignment is cheap for the image side** (−1.50 to −4.42 ImageNet points) and buys zero-shot naming and agreement with people close to CLIP's.
5. **Use it to check objects, not sentences:** it sees what is there, but reads a caption as a bag of objects, treats "no dog" as a dog, and is no realism score.

---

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

**Benchmarks** (Result 6), into `data/sugarcrepe/` and `data/winoground/`. SugarCrepe's photos are COCO photos already in `val2014.zip`. Winoground is gated: accept its licence on [its page](https://huggingface.co/datasets/facebook/winoground) first.

```bash
mkdir -p data/sugarcrepe
for f in add_att add_obj replace_att replace_obj replace_rel swap_att swap_obj; do
  wget -c -P data/sugarcrepe https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/main/data/$f.json
done
.venv/bin/hf download facebook/winoground --repo-type dataset --local-dir data/winoground
```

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

Every option is in [configs/mlp.yaml](configs/mlp.yaml) and can be overridden from the command line (`python scripts/train.py --config mlp train.seed=1`). Each result above ends with the commands that recreate it. Run one GPU job at a time: two together can run out of memory on 8 GB.

## Layout

| Path | Contents |
| --- | --- |
| `align/` | The package: data, frozen encoders, the trained layer, training loop, evaluation, judges |
| `configs/` | Training configs |
| `scripts/` | One script per experiment; each one's docstring says how to run it and what it writes |
| `tests/` | Unit tests |
| `figures/` | The figures on this page |

`data/`, `models/`, `out/` (trained layers) and `results/` (every raw output) are made by the scripts and not kept in git.

---

## Extras: results that are not part of the story

One row per result that does not fit the story; nothing here is needed for the sections above.

| Question | Setup | Result | Where | Possible use |
|---|---|---|---|---|
| Does the text tower need embedding training, or is any language model of that size enough? | Text tower Qwen3-0.6B-Base (next-word prediction only; mean of the last hidden states over the tokens), everything else as Exp 1; 3 seeds; CC3M validation, COCO test, ImageNet, Polaris, Platonic | Validation R@1 23.40 / 23.44 / 23.52 (mean 23.45), against 29.44 for the same model after embedding training (Qwen3-Embedding) and 32.83 for EmbeddingGemma. COCO R@1 19.82 / 14.57; ImageNet zero-shot 28.98; Polaris τ-c 0.4812 | `out/t_qwen3/`, `results/ours/coco.json` (t_qwen3), `results/{imagenet,polaris,platonic}/`; `scripts/experiments.py run t_qwen3` | Footnote to 3.4, or a post: "the embedding training matters more than the model" |
| Does the layer lose more on ImageNet than any reduction to its size would? | ImageNet probe on the raw image features reduced with PCA to the layer's output size: DINOv2-B 1,536 → 512 (ours), DINOv2-L 2,048 → 1,024 (SAIL); same probe as 4.1 | PCA keeps 80.35 (ours) and 82.99 (SAIL), against 81.01 / 83.27 raw and 76.59 / 81.77 after the layer: the layer's cost is not the smaller size | `results/before_clean_scripts_dec28/{ours,sail}.json` (old script, now `old/scripts/11_eval_imagenet.py`; not in the clean `scripts/imagenet.py`) | Footnote to 4.1 |
| Does a wide layer overfit CC3M? | Hidden width 32,768 (109,123,074 parameters, about SAIL's size), seed 0, 10,000 steps; validation every 500 steps | Validation R@1 peaks at 35.35 (step 2,000) and is 31.34 at the last step, while training loss keeps falling (0.2068 at step 9,950); validation loss 8.27 | `out/b_width32768/seed0/{train,val}.csv`, `training.png` | Footnote to 3.7 (why width does not carry over) |
| Do ties between repeated captions change CC3M validation? | 231 of the 13,443 validation pairs have a caption repeated word for word; the logged values count such ties as hits | Counted as misses, validation is 0.08–0.19 lower per run; `e2_both/seed2` stays the best (33.75) | `align/metrics.py` (validation), Result 3 checks | Keep as a note in 3 |
| Does the Platonic paper's own method give the same picture on our encoders? | Mutual kNN@10 on the 1,024 Wikipedia pairs, the paper's method: every layer of DINOv2 against every layer of BLOOMZ-560M, best pair | DINOv2-L × BLOOMZ 0.1063 (the paper's pair), DINOv2-B × BLOOMZ 0.0947; DINOv2-B (best layer) × EmbeddingGemma 0.1300 | `results/platonic/scores.json`, `scripts/platonic.py` | Footnote to 4.2 |
| Does the text tower change what captions alone tell? | COCO caption probes (topic, 80-object mAP), before and after the layer, for each text tower; seed 0 | Captions, topic before → after: EmbeddingGemma 77.38 → 76.10, GTE-large 76.37 → 74.95, Qwen3-Embedding 77.08 → 75.92, Qwen3-0.6B-Base 73.15 → 72.70. Photos stay 80.65 → 78.05–78.70 | `results/coco_probes.json`, `scripts/coco_probes.py` | Footnote to 4.1 |

---

## Credits

The models and methods this builds on: [SAIL](https://arxiv.org/abs/2412.04616) (Zhang et al., CVPR 2025), [DINOv2](https://arxiv.org/abs/2304.07193), [EmbeddingGemma](https://arxiv.org/abs/2509.20354), [GTE](https://arxiv.org/abs/2308.03281), [SigLIP](https://arxiv.org/abs/2303.15343), [LiT](https://arxiv.org/abs/2111.07991), [the Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987), [DreamLIP](https://arxiv.org/abs/2403.17007)'s captions, Polaris, the human ratings from [the Polos paper](https://arxiv.org/abs/2402.18091), and the benchmarks [SugarCrepe](https://arxiv.org/abs/2306.14610) and [Winoground](https://arxiv.org/abs/2204.03162). Each is credited again where it is used.

Photos in the figures come from Flickr through COCO, all CC BY 2.0, CC BY-SA 2.0 or with no known copyright restrictions.
