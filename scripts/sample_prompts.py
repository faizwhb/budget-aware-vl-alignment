"""Result 5: choose the captions to generate images from and the photos to edit. Same seed, same choice, every time.

Usage:
    python scripts/sample_prompts.py                 # -> data/samples/generation.json, data/samples/edits.json
    python scripts/sample_prompts.py --scale 1000    # -> data/samples/{generation,edits}_1000.json

Both draw only from openly licensed COCO Karpathy test photos (align/data/coco.py), so the real photo may be shown
next to the generated or edited one.

Generation (250): spread evenly over COCO's 11 topics plus "people only", one caption per photo (its first).
Edits: one object or one colour swapped in the first caption (the swaps of align/data/changes.py), up to 100 of each,
spread over topics, one edit per photo, none of them a generation photo. At most 3 edits share one object swap
("dog -> cat") and 8 one colour swap (only 13 colour swaps exist), so no single swap dominates.
The edit instruction is the changed caption: "Edit this photo so that it matches: <new caption>".

--scale 1000 keeps exactly that selection and adds to it, from all 5,000 test photos and with a second seed (1):
up to 1,000 prompts, and 600 object plus 400 colour edits, with the per-swap caps raised to 15 and 50. Every item
records its licence; only the openly licensed ones (open_licence: true) may be shown in public.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data import changes  # noqa: E402
from align.data.coco import karpathy_split, openly_licensed, photo_info, topic_labels  # noqa: E402

OUT = ROOT / "data/samples"
SEED, N_GENERATION, N_EDITS_EACH = 0, 250, 100
MAX_PER_SWAP = {"object": 3, "colour": 8}
SWAP_TABLES = {"object": changes.OBJECT_SWAPS, "colour": changes.COLOUR_SWAPS}


def spread(groups: dict, n: int, rng) -> list:
    """Round-robin over the groups in random order, a random member each time, until n are taken"""
    pools = {g: list(rng.permutation(members)) for g, members in groups.items() if len(members)}
    taken = []
    while len(taken) < n and pools:
        for g in list(rng.permutation(list(pools))):
            if pools[g] and len(taken) < n:
                taken.append(pools[g].pop())
            if not pools[g]:
                pools.pop(g)
    return taken


def swapped_words(old: str, new: str) -> tuple[str, str] | None:
    """The one word that differs: ("dog", "cat")"""
    a, b = re.findall(r"[A-Za-z]+", old.lower()), re.findall(r"[A-Za-z]+", new.lower())
    differ = [(x, y) for x, y in zip(a, b) if x != y]
    return differ[0] if len(differ) == 1 and len(a) == len(b) else None


def pick_edits(kind, pool, first, topic, used, n, cap, rng):
    """Round-robin over topics: one edit at a time, skipping photos already used and swaps used `cap` times"""
    candidates = defaultdict(list)  # topic -> [(photo, new caption, swap)]
    for i in pool:
        new = changes.swap_one_word(first[i], SWAP_TABLES[kind])
        swap = new and swapped_words(first[i], new)
        if swap and i not in used:
            candidates[topic[i]].append((i, new, swap))
    taken, per_swap = [], Counter()
    order = {t: list(rng.permutation(len(c))) for t, c in candidates.items()}
    while len(taken) < n and any(order.values()):
        for t in list(rng.permutation(list(order))):
            while order[t]:
                i, new, swap = candidates[t][order[t].pop()]
                if per_swap[swap] < cap and i not in used:
                    taken.append((i, new, swap))
                    per_swap[swap] += 1
                    used.add(i)
                    break
            if len(taken) >= n:
                break
    return taken


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scale", type=int, choices=[250, 1000], default=250)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    test = karpathy_split("test")
    _, topic_ids, names = topic_labels(test.ids)
    topic = [names[t] if t >= 0 else "people only" for t in topic_ids.tolist()]
    first, pool = test.captions[::5], openly_licensed(test.ids)
    open_rows = set(pool)
    rng = np.random.default_rng(SEED)

    def record(i):
        info = photo_info(test.ids[i])
        return {"coco_test_index": int(i), "coco_id": test.ids[i], "file": test.files[i], "topic": topic[i],
                "licence_id": info["license"], "open_licence": i in open_rows, "flickr_url": info["flickr_url"]}

    by_topic = defaultdict(list)
    for i in pool:
        by_topic[topic[i]].append(i)
    chosen = spread(by_topic, N_GENERATION, rng)
    generation = [record(i) | {"prompt": first[i].strip()} for i in chosen]

    edit_record = lambda i, new, swap, kind: record(i) | {
        "kind": kind, "old_caption": first[i].strip(), "new_caption": new.strip(), "swap": list(swap),
        "instruction": f"Edit this photo so that it matches: {new.strip()}"}
    used, edits = set(chosen), []
    for kind in SWAP_TABLES:
        edits += [edit_record(i, new, swap, kind) for i, new, swap in
                  pick_edits(kind, pool, first, topic, used, N_EDITS_EACH, MAX_PER_SWAP[kind], rng)]

    suffix = ""
    if args.scale == 1000:  # keep everything above, add from all 5,000 photos with a second generator
        suffix, rng, everyone = "_1000", np.random.default_rng(SEED + 1), list(range(len(test.ids)))
        rest = defaultdict(list)
        for i in everyone:
            if i not in used:
                rest[topic[i]].append(i)
        more = spread(rest, 1000 - len(generation), rng)
        generation += [record(i) | {"prompt": first[i].strip()} for i in more]
        used |= set(more)
        for kind, target, cap in (("object", 600, 15), ("colour", 400, 50)):
            have = sum(x["kind"] == kind for x in edits)
            edits += [edit_record(i, new, swap, kind) for i, new, swap in
                      pick_edits(kind, everyone, first, topic, used, target - have, cap, rng)]

    (OUT / f"generation{suffix}.json").write_text(json.dumps({"seed": SEED, "items": generation}, indent=1))
    (OUT / f"edits{suffix}.json").write_text(json.dumps({"seed": SEED, "items": edits}, indent=1))
    print(f"generation: {len(generation)} prompts over {len({x['topic'] for x in generation})} topic groups")
    for kind in SWAP_TABLES:
        e = [x for x in edits if x["kind"] == kind]
        print(f"{kind} edits: {len(e)}, {len({tuple(x['swap']) for x in e})} different swaps")


if __name__ == "__main__":
    main()
