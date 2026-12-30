"""COCO with the Karpathy split: the standard test set for image-text search.

Files (in data/coco/, from cocodataset.org and Karpathy's split):
    caption_datasets.zip           dataset_coco.json: which photo is in which split, 5+ captions each
    val2014.zip                    the photos (every Karpathy val and test photo is a COCO val2014 photo)
    annotations_trainval2014.zip   object boxes (for topic labels) and each photo's licence

Karpathy val and test hold 5,000 photos each. Every photo keeps its first 5 captions, so caption j belongs to
photo j // 5. Probes train on val and are tested on test; nothing is ever chosen on test.
"""

import io
import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from PIL import Image

COCO_DIR = Path(__file__).resolve().parents[2] / "data/coco"
CAPTIONS_PER_PHOTO = 5

# Licences under which a photo may be shown in public (COCO's licence ids)
OPEN_LICENCES = {4: "CC BY 2.0", 5: "CC BY-SA 2.0", 7: "No known copyright restrictions"}


@dataclass
class CocoSplit:
    ids: list[int]  # COCO image ids
    files: list[str]  # paths inside val2014.zip
    captions: list[str]  # 5 per photo: captions[5 * i : 5 * i + 5] describe photo i


def karpathy_split(split: str) -> CocoSplit:
    """split: "val" or "test" (5,000 photos each)"""
    with zipfile.ZipFile(COCO_DIR / "caption_datasets.zip") as z:
        items = [i for i in json.loads(z.read("dataset_coco.json"))["images"] if i["split"] == split]
    assert len(items) == 5000 and all(i["filepath"] == "val2014" for i in items)
    return CocoSplit(ids=[i["cocoid"] for i in items],
                     files=[f"val2014/{i['filename']}" for i in items],
                     captions=[s["raw"].strip() for i in items for s in i["sentences"][:CAPTIONS_PER_PHOTO]])


@cache
def annotations() -> dict:
    """instances_val2014.json: categories, object boxes and photo records"""
    with zipfile.ZipFile(COCO_DIR / "annotations_trainval2014.zip") as z:
        return json.loads(z.read("annotations/instances_val2014.json"))


def object_labels(ids: list[int]) -> tuple[list[dict], list[int], list[bool], list[str]]:
    """Which COCO objects each photo holds, from the object boxes; crowd regions are left out.

    share:  per photo, {object name: its largest box's share of the photo's area}
    count:  per photo, the number of boxes
    crowd:  per photo, whether it also has a crowd region (many objects in one box)
    names:  the 80 object names, sorted
    """
    d = annotations()
    names = {c["id"]: c["name"] for c in d["categories"]}
    area = {i["id"]: i["width"] * i["height"] for i in d["images"]}
    row = {i: r for r, i in enumerate(ids)}
    share, count, crowd = [defaultdict(float) for _ in ids], [0] * len(ids), [False] * len(ids)
    for a in d["annotations"]:
        r = row.get(a["image_id"])
        if r is None:
            continue
        if a["iscrowd"]:
            crowd[r] = True
            continue
        count[r] += 1
        name = names[a["category_id"]]
        share[r][name] = max(share[r][name], a["area"] / area[a["image_id"]])
    return [dict(s) for s in share], count, crowd, sorted(names.values())


def topic_labels(ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """What each photo shows, from COCO's object boxes.

    objects (N, 80): 1 if the photo has at least one box of that object
    topic (N,):      the supercategory (animal, vehicle, food, ...) with the largest total box area, people left out;
                     -1 if the photo shows only people or no labelled object
    names:           the 11 topic names, in the order topic counts them
    """
    ann = annotations()
    categories = sorted(ann["categories"], key=lambda c: c["id"])
    column = {c["id"]: i for i, c in enumerate(categories)}
    supercategory = {c["id"]: c["supercategory"] for c in categories}
    names = sorted(set(supercategory.values()) - {"person"})

    row = {image_id: r for r, image_id in enumerate(ids)}
    objects = torch.zeros(len(ids), len(categories))
    area = defaultdict(Counter)  # photo -> supercategory -> summed box area
    for a in ann["annotations"]:
        if a["image_id"] in row:
            r = row[a["image_id"]]
            objects[r, column[a["category_id"]]] = 1
            if supercategory[a["category_id"]] != "person":
                area[r][supercategory[a["category_id"]]] += a["area"]
    topic = torch.tensor([names.index(max(area[r], key=area[r].get)) if area[r] else -1 for r in range(len(ids))])
    return objects, topic, names


@cache
def _photo_records() -> dict:
    return {i["id"]: i for i in annotations()["images"]}


def photo_info(image_id: int) -> dict:
    """COCO's record of one photo: its licence id, flickr_url, ..."""
    return _photo_records()[image_id]


def openly_licensed(ids: list[int]) -> list[int]:
    """Positions (into ids) of the photos that may be shown in public: 1,288 of the 5,000 Karpathy test photos."""
    return [r for r, image_id in enumerate(ids) if photo_info(image_id)["license"] in OPEN_LICENCES]


class PhotoReader:
    """Reads photos straight from val2014.zip (no need to unpack 6 GB)."""

    def __init__(self):
        self.zip = zipfile.ZipFile(COCO_DIR / "val2014.zip")

    def __call__(self, file: str) -> Image.Image:
        return Image.open(io.BytesIO(self.zip.read(file))).convert("RGB")
