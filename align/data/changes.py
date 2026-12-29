"""Small, controlled changes to captions and photos, for testing what an aligned model notices.

Each change touches one thing. Some keep the meaning (a typo, greyscale), some break it (another object, the main
object hidden). Every random choice comes from a seeded generator passed in, so the same seed gives the same test.
"""

import io
import random
import re

from PIL import Image, ImageDraw, ImageFilter

# --- captions

# One-word swaps: the first word found in the table is replaced, nothing else changes ("a dog on a sofa" -> "a cat on a sofa")
OBJECT_SWAPS = {
    "dog": "cat", "cat": "dog", "horse": "cow", "cow": "horse", "giraffe": "elephant", "elephant": "giraffe",
    "zebra": "bear", "bear": "zebra", "sheep": "bird", "bird": "sheep", "bus": "train", "train": "bus", "car": "boat",
    "boat": "car", "truck": "airplane", "airplane": "truck", "plane": "truck", "motorcycle": "bicycle",
    "bicycle": "motorcycle", "bike": "skateboard", "pizza": "cake", "cake": "pizza", "sandwich": "banana",
    "banana": "sandwich", "man": "woman", "woman": "man", "boy": "girl", "girl": "boy", "skateboard": "surfboard",
    "surfboard": "skateboard", "frisbee": "kite", "kite": "frisbee", "bed": "table", "table": "bed", "couch": "toilet",
    "toilet": "couch", "laptop": "clock", "clock": "laptop", "tennis": "baseball", "baseball": "tennis"}
COLOUR_SWAPS = {
    "red": "blue", "blue": "red", "green": "yellow", "yellow": "green", "white": "black", "black": "white",
    "brown": "pink", "pink": "brown", "orange": "purple", "purple": "orange", "gray": "red", "grey": "red"}


def swap_one_word(caption: str, table: dict) -> str | None:
    """Replace the first word that is in the table (a plural "dogs" becomes "cats"). None if no word is in it."""
    done = False

    def replace(match):
        nonlocal done
        word, plural = match[0].lower(), False
        if word not in table and word.endswith("s") and word[:-1] in table:
            word, plural = word[:-1], True
        if done or word not in table:
            return match[0]
        done = True
        return table[word] + ("s" if plural else "")

    changed = re.sub(r"[A-Za-z]+", replace, caption)
    return changed if done else None


def typos(caption: str, rng: random.Random) -> str:
    """Swap two neighbouring, different letters inside a quarter of the words (at least one); words over 3 letters."""
    words = caption.split()
    spots = {i: [j for j in range(len(w) - 1) if w[j:j + 2].isalpha() and w[j].lower() != w[j + 1].lower()]
             for i, w in enumerate(words) if len(w) > 3}
    can_change = [i for i in spots if spots[i]]
    for i in rng.sample(can_change, min(len(can_change), max(1, len(words) // 4))):
        j, w = rng.choice(spots[i]), words[i]
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def shuffle_words(caption: str, rng: random.Random) -> str:
    """The same words in random order, final full stop dropped: the meaning is gone, the words stay."""
    words = caption.rstrip(" .").split()
    rng.shuffle(words)
    return " ".join(words)


# --- photos

def heavy_jpeg(photo: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", quality=8)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def greyscale(photo: Image.Image) -> Image.Image:
    return photo.convert("L").convert("RGB")


def blur(photo: Image.Image) -> Image.Image:
    return photo.filter(ImageFilter.GaussianBlur(4))


def centre_crop(photo: Image.Image, keep: float = 0.6) -> Image.Image:
    w, h = photo.size
    margin = (1 - keep) / 2
    return photo.crop((int(margin * w), int(margin * h), int((1 - margin) * w), int((1 - margin) * h)))


def hide_box(photo: Image.Image, box) -> Image.Image:
    """Paint a grey box over (x, y, width, height), in COCO's box format."""
    photo = photo.copy()
    x, y, w, h = box
    ImageDraw.Draw(photo).rectangle((x, y, x + w, y + h), fill=(124, 116, 104))
    return photo


def main_object_boxes(ids: list[int], annotations: dict) -> list:
    """Box of each photo's largest single non-person object (crowd boxes left out); None if it has none."""
    person = next(c["id"] for c in annotations["categories"] if c["name"] == "person")
    best, wanted = {}, set(ids)
    for a in annotations["annotations"]:
        i = a["image_id"]
        if i in wanted and a["category_id"] != person and not a["iscrowd"] and a["area"] > best.get(i, (0,))[0]:
            best[i] = (a["area"], a["bbox"])
    return [best[i][1] if i in best else None for i in ids]
