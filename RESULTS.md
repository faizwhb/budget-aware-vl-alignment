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

---

## 2. How robust is the aligned pair to changed captions and photos? (SAIL)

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
- **Rewrites:** in a hand check of 24 rewrites, the language model changed a fact in about 5 (recorded in plan.md, not re-checked). Part of the −9.02 may be the rewrites' fault, not SAIL's.

![R@1 after alignment, unchanged vs changed](figures/robustness.png)

Left: R@1, unchanged (grey) against changed (blue). Right: the head-to-head share, with 50% dashed.

Recreate:
```bash
python scripts/sail_coco.py                      # once: the unchanged features
python scripts/sail_robustness.py                # rewrite, encode, score -> results/sail/robustness.json, figures/robustness.png
```

**Clean script checked (Dec 29).**
- **Changes:** every changed caption from `align/data/changes.py` is word-for-word the one used before (all six caption sets), and the 4,930 photos with a main object are the same.
- **Encoders:** re-encoded on a sample (every 50th photo, 100 photos): the lowest cosine against the cached features is 0.99876 (blur) for photos and 0.999998 for captions. Scores use the cached features.
- **Corrected: word order shuffled.** The cached features of the shuffled captions did not come from the shuffles the code makes (lowest cosine 0.81 on the sample; the earlier shuffle could not be recovered). They were re-encoded from the code's shuffles: R@1 34.08 → 33.80, head to head 73.42 → 73.32.
- **One encoding of the unchanged captions:** the old run encoded the 5,000 first captions separately from Result 1; 2,337 came out bit-identical, the rest differ by float16 noise (lowest cosine 0.999997). The clean script uses Result 1's encoding, which moves other rows by at most 0.04 points (2 photos), e.g. unchanged photo → caption R@1 38.84 → 38.82.

**Files.** `scripts/sail_robustness.py`, `align/data/changes.py`; results `results/sail/{robustness.json, rewrites.json, changed.pt}`.

---

## 3. Your own aligner on your own budget

**Idea.** Pick any image backbone and any text backbone, trained separately. Freeze both, and run each over your image-caption pairs **once**, saving the outputs. Training then never touches the backbones: it reads the saved vectors and trains one small layer per side to bring the two spaces together.

**Our choice.**

| Step | What |
|---|---|
| Image backbone (frozen) | DINOv2-B (`facebook/dinov2-base`, 86,580,480 parameters). Feature: CLS token and mean of the patch tokens, 1,536-d. |
| Text backbone (frozen) | EmbeddingGemma 1 (`google/embeddinggemma-300m`, 307,581,696 parameters; text only). Feature: its sentence embedding, 768-d. |
| 1. Cache, once | CC3M training set: 2,905,954 image-caption pairs. Saved as float16: images 8.93 GB, captions 4.46 GB (`data/cc3m_features/`). |
| 2. Align, cheaply | One MLP per side: LayerNorm → Linear 2,048 → GELU → Linear 512, unit length. 6,825,474 trained parameters in total, 16 times fewer than SAIL's layer (109,109,250). SigLIP's sigmoid loss with a learned temperature and bias (`configs/mlp.yaml`). |

### Before training: the frozen pair (Phase C)

COCO test, DINOv2-B CLS (768-d) against EmbeddingGemma (768-d), no layer:
- **Recall at chance:** photo → caption R@1 0.02% (1 of 5,000 photos) and caption → photo R@1 0.004% (1 of 25,000 captions), against 0.02% for chance.
- **Neighbourhoods already overlap:** mutual kNN@10 is 0.161 (chance 0.002), with CKA 0.480. Each space puts similar things together, but the two spaces' coordinates are unrelated.

### Exp 1: train the layer on all of CC3M (original captions, 3 seeds)

| Seed | CC3M validation R@1 (mean of both directions) | Best step (of 10,000) | COCO photo → caption R@1 | COCO caption → photo R@1 |
|---|---|---|---|---|
| 0 | 32.92 | 3,500 | 34.94 | 27.03 |
| 1 | 32.54 | 3,500 | 35.00 | 27.11 |
| 2 | 33.04 | 3,500 | 35.58 | 26.84 |
| **Mean** | **32.83** | | **35.17** | **27.00** |

- **From chance to useful:** COCO R@1 rises from 0.02% / 0.004% to 35.17% / 27.00%. SAIL reaches 54.22 / 42.73 with larger encoders, a 16× larger layer and 8× more data (Result 1).
- **It overfits after step 3,500.** In seed 0, validation R@1 falls from 32.92 at step 3,500 to 30.86 at step 9,999. Over the same span validation loss rises from 3.530 to 3.988 and training loss falls from 2.534 to 1.802. One pass over CC3M is about 709 steps (2,905,954 / 4,096), so the best checkpoint has seen the data about 5 times.

### Exp 2: which captions? (3 seeds each)

All three runs train on the 2,823,019 pairs (97.1% of CC3M) that have an InstructBLIP caption from DreamLIP. With "both", each photo draws one of its two captions at random for every batch.

| Captions | CC3M validation R@1, 3 seeds | Best steps | COCO R@1, mean of 3 seeds (photo → caption / caption → photo) |
|---|---|---|---|
| Original (web alt-text) | 32.83, 32.46, 32.83 (mean 32.70) | 4,000, 5,500, 4,000 | 34.59 / 26.61 |
| InstructBLIP only | 23.94, 23.94, 24.26 (mean 24.05) | 2,500, 2,000, 2,500 | 42.16 / 35.37 |
| Both | 33.63, 33.58, 33.94 (mean 33.72) | 9,500, 7,500, 8,500 | 44.15 / 35.51 |

- **Model-written captions help on COCO.** InstructBLIP captions alone raise COCO by 7.57 points photo → caption and 8.76 caption → photo (42.16 / 35.37 against 34.59 / 26.61). They lower CC3M validation (24.05 against 32.70), whose captions are web alt-text. Using both raises validation too (33.72) and gives the best COCO score (44.15 / 35.51).
- **Spread:** seed-to-seed standard deviation on COCO is 0.17–0.68 points.
- **The best model by CC3M validation is `e2_both/seed2`** (33.94, step 8,500). Every later test uses it.

### Exp 3: what else matters? (seed 0 each)

| Run | CC3M validation R@1 | Best step | COCO R@1 (photo → caption / caption → photo) |
|---|---|---|---|
| Baseline (Exp 1, seed 0) | 32.92 | 3,500 | 34.94 / 27.03 |
| Batch 1,024 | 31.84 | 8,500 | 33.54 / 26.49 |
| Batch 16,384 | 33.15 | 1,500 | 36.44 / 27.18 |
| 3,000 steps instead of 10,000 | 33.42 | 2,999 | 35.44 / 27.13 |
| Shared space 256-d instead of 512 | 32.02 | 4,000 | 34.76 / 26.68 |
| Shared space 1,024-d | 32.81 | 3,500 | 35.14 / 27.38 |
| Cleaned data (1,524,795 pairs) | 31.34 | 1,500 | 36.06 / 27.94 |
| Random 1,524,795 pairs (control) | 30.54 | 1,500 | 33.30 / 25.73 |

- **Most settings barely matter.** Batch size (1,024 to 16,384), run length and the size of the shared space move COCO by at most 1.5 points (photo → caption), and validation by at most 1.1.
- **Cleaning beats an equally large random subset:** COCO 36.06 / 27.94 against 33.30 / 25.73, and validation 31.34 against 30.54. The cleaned run also beats the full data (34.94 / 27.03) on COCO, with 52.5% of the pairs.
- **Cleaning** (`scripts/clean_cc3m.py`):
  1. One pair per caption (lower case; punctuation and spacing ignored): 2,905,954 → 2,024,968.
  2. Drop near-duplicate photos (PCA-256 cosine above 0.95): → 1,905,997.
  3. Drop the 20% our own model scores worst, each half scored by a model trained on the other half: → 1,524,795.
- **The random control** draws 1,524,795 pairs from all of CC3M. It shares 800,584 pairs with the cleaned set, as two independent draws of that size would (expected about 800,089).

![COCO R@1 for every run](figures/runs.png)

Bars: mean over seeds; dots: each seed. Dashed: SAIL (Result 1), with larger encoders, a 16× larger layer and 8× more data.

Recreate:
```bash
python scripts/cache_cc3m.py                     # DINOv2-B over every CC3M photo, once  -> results/features/cc3m/
python scripts/cache_cc3m.py --split validation
python scripts/dreamlip_captions.py              # DreamLIP's captions                     -> results/captions/dreamlip_short.tsv
python scripts/prepare_data.py --captions original ib   # pack, and EmbeddingGemma over the captions -> data/cc3m_features/
python scripts/clean_cc3m.py                     # Exp 3's cleaned and random subsets
python scripts/experiments.py list               # every training command; run one with: experiments.py run e2_both
python scripts/ours_coco.py                      # COCO for the frozen pair and every run -> results/ours/coco.json, figures/runs.png
```

**Clean scripts checked (Dec 29).**
- **Caching:** one CC3M shard (`cc3m-validation-0000`, 840 photos) re-downloaded and re-encoded with `scripts/cache_cc3m.py`: features bit-identical to the cached piece, same keys and captions.
- **DreamLIP captions:** `scripts/dreamlip_captions.py` writes `dreamlip_short.tsv` byte-identical to the one used; 2,823,019 of our 2,905,954 photos (97.15%) have DreamLIP captions.
- **Training:** for all 19 runs, `scripts/experiments.py` resolves to exactly the config saved with the run (`out/<run>/seed<n>/config.yaml`). The only difference is `train.overwrite`, set when three runs were redone, which does not change training. `rows_ib.npy` (2,823,019 rows) is reproduced exactly. The runs were not retrained.
- **COCO:** `scripts/ours_coco.py` reproduces the best step, CC3M validation R@1 and COCO R@1 of all 19 checkpoints, and the frozen pair's recall, mutual kNN (0.1611) and CKA (0.4800). Our towers re-encoded on a sample (every 50th photo and its captions): lowest cosine 0.999997 for photos, 0.9999998 for captions.
- **Cleaning:** rerun in full with the two saved half-models: `rows_clean.npy`, `rows_random.npy` and both halves are byte-identical, and so is every count (2,024,968 → 1,905,997 → 1,524,795; 800,584 pairs shared with the control).
- **Corrected:**
  - **Before training, caption → photo R@1** is 0.004% (1 of 25,000 captions), not 0.00% (0 of 25,000). The stored value had been rounded to 0.00.
  - **Exp 1's mean caption → photo R@1** is 27.00, not 26.99. The seeds are 27.032, 27.112 and 26.844; 26.99 came from averaging their rounded values.
- **CC3M validation ties:** the logged validation values (and the choice of best step) count ties between word-for-word repeated captions as hits; 231 of the 13,443 validation pairs have such a caption. Counted as misses, validation is 0.08–0.19 lower per run, and `e2_both/seed2` stays the best (33.75).

**Files.** Scripts: `scripts/{cache_cc3m,dreamlip_captions,prepare_data,clean_cc3m,experiments,train,ours_coco}.py`; config: `configs/mlp.yaml`; package: `align/` (training), `align/evaluation/similarity.py`. Results: `out/<run>/seed<n>/`, `results/ours/coco.json`, `results/cleaning/stats.json`.
