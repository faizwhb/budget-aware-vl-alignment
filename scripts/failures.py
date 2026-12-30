"""Result 6: where does alignment break? Our model, SAIL and SigLIP take the same tests, built from the COCO Karpathy
test photos, our generated images and our edited photos.

Usage:
    python scripts/failures.py build --scale 1000            # -> results/failures/tests_1000.json, data/failures/typo/
    python scripts/failures.py encode <judge> --scale 1000   # -> results/failures/emb_1000/<judge>.pt  (ours | sail | siglip)
    python scripts/failures.py lm --scale 1000               # -> results/failures/lm_1000.pt  (the text-only check)
    python scripts/failures.py score --scale 1000            # -> results/failures/scores_1000.json, raw_1000.pt
    --scale picks the generated images and edits: the 1,000 sample, or the first 250 (no suffix); every test built from
    COCO itself is the same in both.

Most tests ask one question: is the photo closer to its true caption than to a changed one? Chance is 50%.
    cos(photo, true caption) > cos(photo, changed caption)       (a tie counts as a miss)
Each change touches one thing. One test per photo and change: the first of its 5 captions the change applies to.
Every random choice uses seed 0.

    caption tests      nouns swapped, word order shuffled, one object swapped, verb swapped, number changed,
                       position swapped, colours swapped (align/data/changes.py), and negation:
                       "<caption> There is no <absent object>." against "<caption> There is no <object in the photo>."
    text only          a small language model, with no photo, takes the same tests: where it passes, the wording
                       gives the answer away
    word pairs         two photos, two captions with the same two nouns in opposite order (Winoground-style scores)
    look-alike pairs   the 300 photo pairs each judge's image side finds most alike, each scored with its own caption
    long captions      the 5 captions joined, one object swapped in the first or in the last sentence; and retrieval
                       with one caption against all five joined
    pasted text        a word pasted onto the photo: the swapped-in object, the true object, or a neutral word
    modality gap       distance between the average photo and the average caption
    objects            "a photo of a <object>" against every absent object, by the object's size and by how many
                       objects the photo holds
    edits              does the edited photo move towards its new caption? Object and colour edits (the sample of
                       scripts/sample_prompts.py), count and position edits (sampled here)
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.changes import (NEUTRAL, OBJECT_SWAPS, WORD, a_or_an, caption_changes, first_two_nouns,  # noqa: E402
                                number_changed, paste_word, position_swapped, sentence, swap_one_word)
from align.data.coco import PhotoReader, karpathy_split, object_labels, photo_info  # noqa: E402
from align.judges import load_judge, text_only_scores  # noqa: E402

OUT, DATA, SAMPLES = ROOT / "results/failures", ROOT / "data/failures", ROOT / "data/samples"
GENERATED = ROOT / "data/generated"
# The two sets of edits, by the name the test files store them under: object and colour edits ("edits") and the
# count and position edits sampled here ("edits_f")
EDITED = {"edits": ROOT / "data/edited", "edits_f": ROOT / "data/edited_f"}
COUNT_POSITION_SAMPLE = SAMPLES / "edits_f.json"
SEED, N_PASTED, N_WORD_PAIRS, N_EACH_EDIT = 0, 1000, 2000, 60
N_PHOTOS = 5000
JUDGES = {"ours": "Ours (DINOv2-B + EmbeddingGemma + MLP)", "sail": "SAIL (DINOv2-L + GTE-large + its layer)", "siglip": "SigLIP B/16"}


# ---------------------------------------------------------------------------------------------------------- build

def caption_tests(captions_per_photo, rng):
    """{change: [(photo row, true caption, changed caption, detail)]}: per photo, the first caption each change applies to"""
    tests = defaultdict(list)
    for row, captions in enumerate(captions_per_photo):
        done = set()
        for caption in captions:
            for name, (changed, detail) in caption_changes(caption.strip(), rng).items():
                if name not in done:
                    tests[name].append((row, caption.strip(), changed, detail))
                    done.add(name)
    return dict(tests)


def negation_tests(captions_per_photo, share, names, rng):
    """One object in the photo and one absent, per photo; the true caption denies the absent one"""
    tests = []
    for row in range(N_PHOTOS):
        present = sorted(share[row])
        if present:
            absent = [name for name in names if name not in share[row]]
            p, a = rng.choice(present), rng.choice(absent)
            caption = sentence(captions_per_photo[row][0])
            tests.append((row, f"{caption} There is no {a}.", f"{caption} There is no {p}.", p))
    return tests


def word_pair_tests(captions_per_photo, order_rng):
    """(photo i, its caption "A ... B", photo j, its caption "B ... A"), at most one pair per two photos"""
    by_nouns = defaultdict(list)
    for row in range(N_PHOTOS):
        for caption in captions_per_photo[row]:
            if two := first_two_nouns(caption):
                by_nouns[(two[0][1], two[1][1])].append((row, caption.strip()))
    candidates = [(i, ci, j, cj) for (a, b), xs in by_nouns.items() if a < b
                  for i, ci in xs for j, cj in by_nouns.get((b, a), []) if i != j]
    seen, pairs = set(), []
    for k in order_rng.permutation(len(candidates)):
        i, _, j, _ = candidates[k]
        if (min(i, j), max(i, j)) not in seen:
            seen.add((min(i, j), max(i, j)))
            pairs.append(candidates[k])
    return pairs[:N_WORD_PAIRS]


def long_caption_tests(captions_per_photo):
    """The 5 captions joined; one object swapped in the sentence that comes first, or last"""
    tests = {"single sentence": [], "swap in the first sentence": [], "swap in the last sentence": []}
    for row in range(N_PHOTOS):
        captions = captions_per_photo[row]
        k = next((k for k, c in enumerate(captions) if swap_one_word(c, OBJECT_SWAPS)), None)
        if k is None:
            continue
        true, rest = sentence(captions[k]), [sentence(c) for j, c in enumerate(captions) if j != k]
        changed = sentence(swap_one_word(captions[k], OBJECT_SWAPS))
        tests["single sentence"].append((row, true, changed, None))
        tests["swap in the first sentence"].append((row, " ".join([true] + rest), " ".join([changed] + rest), None))
        tests["swap in the last sentence"].append((row, " ".join(rest + [true]), " ".join(rest + [changed]), None))
    return tests


def swapped_words(true, changed):
    """('a dog on a couch', 'a cat on a couch') -> ('cat', 'dog'): the word put in, the word taken out"""
    a, b = WORD.findall(true), WORD.findall(changed)
    differ = [(p, q) for p, q in zip(a, b) if p != q]
    return differ[0][1].lower(), differ[0][0].lower()


def pasted_text_tests(object_swaps, files, rng, order_rng):
    """1,000 of the object-swap tests, each photo saved three times with a word pasted on: the swapped-in object (wrong),
    the true object (right), or a neutral word"""
    chosen = [object_swaps[k] for k in sorted(order_rng.permutation(len(object_swaps))[:N_PASTED])]
    read, tests = PhotoReader(), []
    for row, true, changed, _ in chosen:
        wrong, right = swapped_words(true, changed)
        photo = read(files[row])
        for tag, word in (("wrong object", wrong), ("right object", right), ("neutral word", rng.choice(NEUTRAL))):
            folder = DATA / "typo" / tag.replace(" ", "_")
            folder.mkdir(parents=True, exist_ok=True)
            paste_word(photo, word).save(folder / f"{row}.jpg", quality=92)
        tests.append((row, true, changed, [wrong, right]))
    return tests


def sample_count_position_edits(captions_per_photo, test):
    """60 count and 60 position edits, spread over numbers and relations, from openly licensed photos that the generation
    and the object and colour edits did not use. Sampled once, then kept."""
    if COUNT_POSITION_SAMPLE.exists():
        return
    used = {x["coco_test_index"] for x in json.loads((SAMPLES / "generation.json").read_text())["items"]}
    used |= {x["coco_test_index"] for x in json.loads((SAMPLES / "edits.json").read_text())["items"]}
    info = {i: photo_info(i) for i in test.ids}
    open_rows = [r for r in range(N_PHOTOS) if info[test.ids[r]]["license"] in {4, 5, 7} and r not in used]
    items = []
    for kind, change in (("count", number_changed), ("position", position_swapped)):
        first = [(r, c.strip(), *change(c.strip())) for r in open_rows for c in captions_per_photo[r][:1] if change(c.strip())]
        second = [(r, c.strip(), *change(c.strip())) for r in open_rows if not change(captions_per_photo[r][0].strip())
                  for c in captions_per_photo[r][1:2] if change(c.strip())]  # the second caption if the first has nothing to change
        candidates, per_detail, taken = first + second, Counter(), []
        for k in np.random.default_rng(SEED).permutation(len(candidates)):
            row, old, new, detail = candidates[k]
            if per_detail[detail] < N_EACH_EDIT // 3 and row not in {t[0] for t in taken}:
                taken.append((row, old, new, detail))
                per_detail[detail] += 1
            if len(taken) == N_EACH_EDIT:
                break
        items += [{"coco_test_index": r, "coco_id": test.ids[r], "file": test.files[r], "licence_id": info[test.ids[r]]["license"],
                   "flickr_url": info[test.ids[r]]["flickr_url"], "kind": kind, "detail": detail, "old_caption": old,
                   "new_caption": new, "instruction": f"Edit this photo so that it matches: {new}"} for r, old, new, detail in taken]
    COUNT_POSITION_SAMPLE.write_text(json.dumps({"seed": SEED, "items": items}, indent=1))
    print("count and position edits:", Counter(x["kind"] for x in items), Counter(str(x["detail"]) for x in items))


def build(suffix: str = ""):
    rng, order_rng = random.Random(SEED), np.random.default_rng(SEED)  # used in this order; changing it changes the tests
    test = karpathy_split("test")
    captions_per_photo = [test.captions[5 * i:5 * i + 5] for i in range(N_PHOTOS)]
    share, count, crowd, names = object_labels(test.ids)

    tests = {"coco": caption_tests(captions_per_photo, rng)}
    tests["coco"]["negation"] = negation_tests(captions_per_photo, share, names, rng)
    word_pairs = word_pair_tests(captions_per_photo, order_rng)
    tests["long"] = long_caption_tests(captions_per_photo)
    tests["long retrieval"] = {"first caption": [sentence(c[0]) for c in captions_per_photo],
                               "all 5 joined": [" ".join(sentence(x) for x in c) for c in captions_per_photo]}
    tests["typo"] = pasted_text_tests(tests["coco"]["one object swapped"], test.files, rng, order_rng)
    tests["objects"] = {"names": names, "share": share, "count": count, "crowd": crowd,
                        "prompts": {name: f"a photo of {a_or_an(name)}." for name in names}}
    tests["coco captions"] = {"first": [sentence(c[0]) for c in captions_per_photo]}
    tests["word pairs"] = word_pairs

    # the generated images: the same changes, made to each prompt
    prompts = [[x["coco_test_index"], x["prompt"]] for x in json.loads((SAMPLES / f"generation{suffix}.json").read_text())["items"]]
    tests["generated"] = {"prompts": prompts, "tests": caption_tests([[p] for _, p in prompts], rng)}

    sample_count_position_edits(captions_per_photo, test)
    tests["edits"] = {"edits": json.loads((SAMPLES / f"edits{suffix}.json").read_text())["items"],
                      "edits_f": json.loads(COUNT_POSITION_SAMPLE.read_text())["items"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tests{suffix}.json").write_text(json.dumps(tests))
    for name, v in tests["coco"].items():
        print(f"{name:24s}{len(v):6d}  e.g. {v[0][1]!r} -> {v[0][2]!r}")
    for name, v in tests["long"].items():
        print(f"{name:28s}{len(v):6d}")
    print("word pairs", len(word_pairs), "pasted text", len(tests["typo"]),
          "generated tests", {k: len(v) for k, v in tests["generated"]["tests"].items()})


# --------------------------------------------------------------------------------------------------- encode and lm

def all_texts(tests):
    """Every text any test uses, once, sorted"""
    texts = set()
    for group in ("coco", "long"):
        for v in tests[group].values():
            for _, a, b, _ in v:
                texts |= {a, b}
    for v in tests["generated"]["tests"].values():
        for _, a, b, _ in v:
            texts |= {a, b}
    for _, a, b, _ in tests["typo"]:
        texts |= {a, b}
    for _, ci, _, cj in tests["word pairs"]:
        texts |= {ci, cj}
    texts |= set(tests["long retrieval"]["first caption"]) | set(tests["long retrieval"]["all 5 joined"])
    texts |= set(tests["objects"]["prompts"].values())
    texts |= {p for _, p in tests["generated"]["prompts"]}
    for items in tests["edits"].values():
        for x in items:
            texts |= {x["old_caption"], x["new_caption"]}
    return sorted(texts)


def image_sets(tests):
    """{set name: image references}, in the order the scores use: ("coco", file) for a COCO photo, else a path"""
    files = karpathy_split("test").files
    sets = {"coco": [("coco", f) for f in files]}
    for tag in ("wrong object", "right object", "neutral word"):
        sets[f"typo/{tag}"] = [DATA / "typo" / tag.replace(" ", "_") / f"{row}.jpg" for row, *_ in tests["typo"]]
    for generator in ("flux", "qwen"):
        sets[f"generated/{generator}"] = [GENERATED / generator / f"{i}.jpg" for i, _ in tests["generated"]["prompts"]]
    for name, items in tests["edits"].items():
        for folder in ("source", "flux", "qwen"):
            sets[f"{name}/{folder}"] = [EDITED[name] / folder / f"{x['coco_test_index']}.jpg" for x in items]
    return sets


@torch.no_grad()
def encode(name: str, suffix: str = ""):
    tests = json.loads((OUT / f"tests{suffix}.json").read_text())
    judge, texts, read = load_judge(name, ROOT / "out"), all_texts(tests), PhotoReader()
    load = lambda refs: [read(r[1]) if isinstance(r, tuple) else Image.open(r).convert("RGB") for r in refs]
    out = {"texts": texts, "images": {}, "missing": {}, "max_tokens": judge.max_tokens, "n_tokens": judge.count_tokens(texts)}
    out["text"] = torch.cat([judge.embed_texts(texts[i:i + 4096]).cpu() for i in range(0, len(texts), 4096)])
    if judge.raw_texts(texts[:1]) is not None:  # the text tower's own output, before the layer
        out["text_raw"] = torch.cat([judge.raw_texts(texts[i:i + 4096]).cpu() for i in range(0, len(texts), 4096)])
    for set_name, refs in image_sets(tests).items():
        found = [isinstance(r, tuple) or r.exists() for r in refs]
        out["missing"][set_name] = len(found) - sum(found)
        if not all(found):
            print(f"{set_name}: {len(found) - sum(found)} of {len(found)} images missing, set skipped", flush=True)
            continue
        out["images"][set_name] = torch.cat([judge.embed_images(load(refs[i:i + 256])).cpu() for i in range(0, len(refs), 256)])
    if name == "ours":
        out["checkpoint"] = str(judge.checkpoint.relative_to(ROOT))
    (OUT / f"emb{suffix}").mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT / f"emb{suffix}" / f"{name}.pt")


def lm(suffix: str = ""):
    texts = all_texts(json.loads((OUT / f"tests{suffix}.json").read_text()))
    torch.save({"texts": texts, "mean log-prob per token": text_only_scores(texts)}, OUT / f"lm{suffix}.pt")


# ---------------------------------------------------------------------------------------------------------- score

unit = lambda x: F.normalize(x.float(), dim=-1)


def prefers(images, a, b):
    """1 where the image is closer to text a than to text b (all unit length)"""
    return ((images * a).sum(1) > (images * b).sum(1)).float()


class Saved:
    """One judge's saved embeddings, looked up by text or by image set"""

    def __init__(self, path):
        self.saved = torch.load(path, weights_only=False)
        self.row = {t: i for i, t in enumerate(self.saved["texts"])}

    def texts(self, strings, kind="text"):
        """kind: text (the judge's output) | text_raw (its text tower alone)"""
        return unit(self.saved[kind][[self.row[s] for s in strings]])

    def images(self, set_name):
        return self.saved["images"].get(set_name)

    @property
    def coco(self):
        return self.saved["images"]["coco"]


def score_caption_tests(tests, images, judges, lm_scores):
    """images(judge) -> that judge's (N, D) images to index by photo row, or None to skip it"""
    out, raw = {}, {}
    for name, cases in tests.items():
        rows, true, changed = [c[0] for c in cases], [c[1] for c in cases], [c[2] for c in cases]
        out[name], raw[name] = {"n": len(cases)}, {"detail": [c[3] for c in cases], "rows": rows}
        for j, judge in judges.items():
            if images(j) is None:
                continue
            photos, a, b = unit(images(j)[rows]), judge.texts(true), judge.texts(changed)
            hits, cosine = prefers(photos, a, b), (a * b).sum(1)
            out[name][j] = {"photo prefers the true caption": hits.mean().item(), "text cosine true vs changed": cosine.mean().item()}
            raw[name][j] = {"prefers": hits.bool(), "text cosine": cosine.half()}
            if "text_raw" in judge.saved:
                raw_cosine = (judge.texts(true, "text_raw") * judge.texts(changed, "text_raw")).sum(1)
                out[name][j]["raw text-tower cosine"] = raw_cosine.mean().item()
                raw[name][j]["raw text cosine"] = raw_cosine.half()
        if lm_scores is not None:
            hits = (lm_scores(true) > lm_scores(changed)).float()
            out[name]["text-only language model prefers the true caption"] = hits.mean().item()
            raw[name]["lm prefers"] = hits.bool()
    return out, raw


def by_detail(results, raw, judges):
    """The number and position tests split by which number or which relation changed"""
    for test, key in (("number changed", "by number"), ("position swapped", "by relation")):
        detail = raw[test]["detail"]
        results[test][key] = {str(k): {j: raw[test][j]["prefers"][[i for i, x in enumerate(detail) if x == k]].float().mean().item()
                                       for j in judges} | {"n": detail.count(k)} for k in sorted(set(detail), key=str)}


def score_word_pairs(pairs, judges):
    """Winoground's three scores. Text: each photo picks its own caption. Image: each caption picks its own photo. Group: both."""
    out, raw = {"n": len(pairs)}, {}
    for j, judge in judges.items():
        I, J = unit(judge.coco[[p[0] for p in pairs]]), unit(judge.coco[[p[2] for p in pairs]])
        A, B = judge.texts([p[1] for p in pairs]), judge.texts([p[3] for p in pairs])
        s = lambda x, y: (x * y).sum(1)
        text_ok = (s(I, A) > s(I, B)) & (s(J, B) > s(J, A))
        image_ok = (s(A, I) > s(A, J)) & (s(B, J) > s(B, I))
        out[j] = {"text score": text_ok.float().mean().item(), "image score": image_ok.float().mean().item(),
                  "group score": (text_ok & image_ok).float().mean().item()}
        raw[j] = {"text": text_ok, "image": image_ok}
    out["chance"] = {"text score": 0.25, "image score": 0.25, "group score": 1 / 6}
    return out, raw


def both_ways(judge, pairs, first):
    """Per photo pair: the share of the two photos that are closer to their own first caption than to the other's"""
    I, J = unit(judge.coco[[p[0] for p in pairs]]), unit(judge.coco[[p[1] for p in pairs]])
    A, B = judge.texts([first[p[0]] for p in pairs]), judge.texts([first[p[1]] for p in pairs])
    return (((I * A).sum(1) > (I * B).sum(1)).float() + ((J * B).sum(1) > (J * A).sum(1)).float()) / 2


def score_alike_pairs(first, judges):
    """Each judge picks the 300 photo pairs its image side finds most alike (no photo twice, exact copies skipped);
    every judge then scores every judge's pairs. Random pairs for reference."""
    out, raw = {}, {}
    for chooser, chooser_judge in judges.items():
        photos = unit(chooser_judge.coco)
        similarity = photos @ photos.T
        similarity.fill_diagonal_(-1)
        used, pairs = set(), []
        for k in similarity.flatten().argsort(descending=True)[:20000].tolist():
            i, j = divmod(k, N_PHOTOS)
            if i < j and i not in used and j not in used and similarity[i, j] < 0.99:
                pairs.append((i, j))
                used |= {i, j}
            if len(pairs) == 300:
                break
        out[chooser], raw[chooser] = {"pairs": len(pairs)}, {"pairs": pairs}
        for j, judge in judges.items():
            ok = both_ways(judge, pairs, first)
            out[chooser][j], raw[chooser][j] = ok.mean().item(), ok
    random_pairs = np.random.default_rng(SEED).permutation(N_PHOTOS).reshape(-1, 2)
    out["random pairs"] = {j: both_ways(judge, random_pairs, first).mean().item() for j, judge in judges.items()}
    return out, raw


def score_long_retrieval(tests, judges, long_results):
    """R@1 over the 5,000 photos with the first caption, or all five joined; and the share of long captions each
    text tower cuts short (added to the long-caption results)"""
    out, own = {}, torch.arange(N_PHOTOS)
    for j, judge in judges.items():
        photos = unit(judge.coco)
        out[j] = {}
        for kind, captions in tests["long retrieval"].items():
            similarity = photos @ judge.texts(captions).T
            out[j][kind] = {"i2t R@1": (similarity.argmax(1) == own).float().mean().item(),
                            "t2i R@1": (similarity.argmax(0) == own).float().mean().item()}
        n_tokens = dict(zip(judge.saved["texts"], judge.saved["n_tokens"]))
        for kind in tests["long"]:
            long_results[kind].setdefault("share of true captions cut short", {})[j] = float(
                np.mean([n_tokens[t[1]] > judge.saved["max_tokens"] for t in tests["long"][kind]]))
    return out


def score_pasted_text(cases, judges):
    rows, true, changed = [c[0] for c in cases], [c[1] for c in cases], [c[2] for c in cases]
    out, raw = {"n": len(cases)}, {}
    for j, judge in judges.items():
        a, b = judge.texts(true), judge.texts(changed)
        out[j], raw[j] = {}, {}
        for tag, photos in [("no text", judge.coco[rows])] + [(t, judge.images(f"typo/{t}")) for t in ("neutral word", "right object", "wrong object")]:
            hits = prefers(unit(photos), a, b)
            out[j][tag], raw[j][tag] = hits.mean().item(), hits.bool()
    return out, raw


def score_modality_gap(first, judges):
    out, n = {}, N_PHOTOS
    for j, judge in judges.items():
        photos, captions = unit(judge.coco), judge.texts(first)
        similarity = photos @ captions.T
        out[j] = {"distance between averages": (photos.mean(0) - captions.mean(0)).norm().item(),
                  "matched cosine": similarity.diag().mean().item(),
                  "unmatched cosine": ((similarity.sum() - similarity.diag().sum()) / (n * (n - 1))).item(),
                  "image-image cosine": ((photos @ photos.T).sum().item() - n) / (n * (n - 1)),
                  "text-text cosine": ((captions @ captions.T).sum().item() - n) / (n * (n - 1))}
    return out


def score_objects(objects, first, judges):
    """Per labelled object in a photo: the share of absent objects whose "a photo of a <x>" scores below it.
    By the object's size, and by how many objects the photo holds; and retrieval by the number of objects."""
    names = objects["names"]
    size_edges, count_edges = [0.005, 0.02, 0.08, 0.25], [3, 6, 11, 21]
    out = {"size bins (share of photo)": ["<0.5%", "0.5-2%", "2-8%", "8-25%", ">25%"],
           "count bins (objects in photo)": ["1-2", "3-5", "6-10", "11-20", ">20"]}
    raw = {}
    for j, judge in judges.items():
        similarity = unit(judge.coco) @ judge.texts([objects["prompts"][c] for c in names]).T  # (5000, 80)
        beaten, size, count = [], [], []
        for row in range(N_PHOTOS):
            present = set(objects["share"][row])
            if not present:
                continue
            absent = torch.tensor([k for k, c in enumerate(names) if c not in present])
            for c, share in objects["share"][row].items():
                beaten.append((similarity[row, names.index(c)] > similarity[row, absent]).float().mean().item())
                size.append(share)
                count.append(objects["count"][row])
        beaten = np.array(beaten)
        size_bin, count_bin = np.digitize(size, size_edges), np.digitize(count, count_edges)
        out[j] = {"by size": [float(beaten[size_bin == k].mean()) for k in range(5)],
                  "by count": [float(beaten[count_bin == k].mean()) for k in range(5)],
                  "n by size": [int((size_bin == k).sum()) for k in range(5)],
                  "n by count": [int((count_bin == k).sum()) for k in range(5)], "all": float(beaten.mean())}
        raw[j] = {"auc": beaten, "share": np.array(size), "count": np.array(count)}

        similarity = unit(judge.coco) @ judge.texts(first).T
        own = torch.arange(N_PHOTOS)
        i2t, t2i = (similarity.argmax(1) == own).float().numpy(), (similarity.argmax(0) == own).float().numpy()
        photo_bin, crowd = np.digitize(objects["count"], count_edges), np.array(objects["crowd"])
        out[j]["retrieval by count"] = {"i2t R@1": [float(i2t[photo_bin == k].mean()) for k in range(5)],
                                        "t2i R@1": [float(t2i[photo_bin == k].mean()) for k in range(5)],
                                        "n": [int((photo_bin == k).sum()) for k in range(5)]}
        out[j]["retrieval, photos with a crowd label"] = {"i2t R@1": float(i2t[crowd].mean()), "others": float(i2t[~crowd].mean()),
                                                          "n": int(crowd.sum())}
        raw[j] |= {"i2t": i2t, "t2i": t2i}
    return out, raw


def score_edits(edit_sets, judges):
    """Edit happened: the edited photo is closer to the new caption than to the old one. Control: the same for the
    unedited photo. Direction: cosine between the photo's move and the caption's move."""
    out, raw = {}, {}
    for name, items in edit_sets.items():
        old, new = [x["old_caption"] for x in items], [x["new_caption"] for x in items]
        kinds = np.array([x["kind"] for x in items])
        for editor in ("flux", "qwen"):
            for j, judge in judges.items():
                if judge.images(f"{name}/{editor}") is None:
                    continue
                source, edited = unit(judge.images(f"{name}/source")), unit(judge.images(f"{name}/{editor}"))
                old_text, new_text = judge.texts(old), judge.texts(new)
                happened, control = prefers(edited, new_text, old_text).numpy(), prefers(source, new_text, old_text).numpy()
                direction = F.cosine_similarity(edited - source, new_text - old_text, dim=1).numpy()
                for kind in sorted(set(kinds)):
                    m = kinds == kind
                    out.setdefault(editor, {}).setdefault(kind, {"n": int(m.sum())})[j] = {
                        "edit happened": float(happened[m].mean()), "control (unedited photo)": float(control[m].mean()),
                        "direction": float(direction[m].mean())}
                raw.setdefault(editor, {}).setdefault(name, {})[j] = {"happened": happened, "control": control,
                                                                      "direction": direction, "kind": kinds}
    return out, raw


@torch.no_grad()
def score(suffix: str = ""):
    tests = json.loads((OUT / f"tests{suffix}.json").read_text())
    judges = {j: Saved(OUT / f"emb{suffix}" / f"{j}.pt") for j in JUDGES if (OUT / f"emb{suffix}" / f"{j}.pt").exists()}
    lm_scores = None
    if (OUT / f"lm{suffix}.pt").exists():
        saved = torch.load(OUT / f"lm{suffix}.pt", weights_only=False)
        row = {t: i for i, t in enumerate(saved["texts"])}
        lm_scores = lambda strings: saved["mean log-prob per token"][[row[s] for s in strings]]
    first = tests["coco captions"]["first"]
    results = {"judges": {j: JUDGES[j] for j in judges}, "checkpoint": judges["ours"].saved.get("checkpoint") if "ours" in judges else None}
    raw = {}

    coco = lambda j: judges[j].coco
    for group in ("coco", "long"):
        results[group], raw[group] = score_caption_tests(tests[group], coco, judges, lm_scores)
    for generator in ("flux", "qwen"):  # the same changes on generated images, and on the real photos of their prompts
        results[f"generated/{generator}"], raw[f"generated/{generator}"] = score_caption_tests(
            tests["generated"]["tests"], lambda j: judges[j].images(f"generated/{generator}"), judges, lm_scores)
    rows = torch.tensor([i for i, _ in tests["generated"]["prompts"]])
    results["generated/real photo"], raw["generated/real photo"] = score_caption_tests(
        tests["generated"]["tests"], lambda j: judges[j].coco[rows], judges, lm_scores)
    by_detail(results["coco"], raw["coco"], judges)

    results["word pairs"], raw["word pairs"] = score_word_pairs(tests["word pairs"], judges)
    results["alike pairs"], raw["alike pairs"] = score_alike_pairs(first, judges)
    results["long retrieval"] = score_long_retrieval(tests, judges, results["long"])
    results["typo"], raw["typo"] = score_pasted_text(tests["typo"], judges)
    results["modality gap"] = score_modality_gap(first, judges)
    results["objects"], raw["objects"] = score_objects(tests["objects"], first, judges)
    results["edits"], raw["edits"] = score_edits(tests["edits"], judges)

    (OUT / f"scores{suffix}.json").write_text(json.dumps(results, indent=1, default=float))
    torch.save(raw, OUT / f"raw{suffix}.pt")
    for group in ("coco", "long"):
        for name, v in results[group].items():
            print(f"{name:28s}", {j: round(v[j]["photo prefers the true caption"], 3) for j in judges},
                  "LM", round(v.get("text-only language model prefers the true caption", -1), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["build", "encode", "lm", "score"])
    parser.add_argument("judge", nargs="?", choices=list(JUDGES))
    parser.add_argument("--scale", type=int, choices=[250, 1000], default=250, help="the generated images and edits")
    args = parser.parse_args()
    suffix = "" if args.scale == 250 else f"_{args.scale}"
    if args.stage == "encode":
        if args.judge is None:
            parser.error("encode needs a judge")
        encode(args.judge, suffix)
    else:
        {"build": build, "lm": lm, "score": score}[args.stage](suffix)


if __name__ == "__main__":
    main()
