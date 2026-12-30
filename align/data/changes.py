"""Small, controlled changes to captions and photos, for testing what an aligned model notices.

Each change touches one thing. Some keep the meaning (a typo, greyscale), some break it (another object, the main
object hidden). Every random choice comes from a seeded generator passed in, so the same seed gives the same test.
"""

import io
import random
import re

from PIL import Image, ImageDraw, ImageFilter, ImageFont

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


# --- captions, one detail at a time (Result 6): who does what, which colour, how many, where, what is not there

NOUNS = """person man woman boy girl child kid lady guy player bicycle bike car motorcycle airplane plane bus train truck boat
bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag suitcase frisbee kite skateboard
surfboard snowboard bottle cup fork knife spoon bowl banana apple sandwich broccoli carrot pizza donut cake chair couch
sofa bed toilet laptop computer keyboard phone microwave oven toaster sink refrigerator fridge book clock vase table desk
plate street road field grass water tree building beach window wall floor counter sidewalk ball bat racket hat shirt bag
box door shelf fence sign pole kitchen room ocean hill mountain snow sand wave park""".split()
IRREGULAR = {"man": "men", "woman": "women", "person": "people", "child": "children", "sheep": "sheep", "lady": "ladies",
             "knife": "knives", "shelf": "shelves", "bus": "buses", "box": "boxes", "glass": "glasses"}
SINGULAR = {p: s for s, p in IRREGULAR.items()}
VERBS = {"sitting": "standing", "standing": "sitting", "laying": "standing", "lying": "standing", "walking": "sitting",
         "running": "sitting", "riding": "pushing", "holding": "throwing", "throwing": "holding", "eating": "holding",
         "flying": "holding", "sleeping": "eating", "playing": "watching", "watching": "playing", "parked": "driving",
         "driving": "parked", "open": "closed", "closed": "open", "empty": "full", "full": "empty"}
COLOURS = "red blue green yellow white black brown pink orange purple gray grey".split()
NUMBERS = "two three four five six seven eight nine ten".split()
POSITIONS = [("in front of", "behind"), ("behind", "in front of"), ("on top of", "under"), ("underneath", "on top of"),
             ("beneath", "on top of"), ("under", "on top of"), ("above", "below"), ("below", "above"), ("left", "right"),
             ("right", "left"), ("inside", "outside"), ("outside", "inside"), ("top", "bottom"), ("bottom", "top")]
WORD = re.compile(r"[A-Za-z]+")


def plural(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w.endswith(("s", "sh", "ch", "x")):
        return w + "es"
    if w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def noun(token):
    """'Dogs' -> ('dog', True); 'man' -> ('man', False); anything else -> None"""
    w = token.lower()
    if w in NOUNS:
        return w, False
    if w in SINGULAR:
        return SINGULAR[w], True
    for cut, add in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(cut) and w[:-len(cut)] + add in NOUNS and plural(w[:-len(cut)] + add) == w:
            return w[:-len(cut)] + add, True
    return None


def same_case(new, old):
    if old.isupper() and len(old) > 1:
        return new.upper()
    return new.capitalize() if old[0].isupper() else new


def fix_article(head, word):
    """'... an' + 'wave' -> '... a': the article right before a swapped word must fit it"""
    m = re.search(r"\b(a|an|A|An)\s+$", head)
    if not m:
        return head
    want = "an" if word[0].lower() in "aeiou" else "a"
    return head[:m.start()] + same_case(want, m[1]) + head[m.end(1):]


def first_two_nouns(c):
    """The first two different nouns: [(match, lemma, is_plural), ...]"""
    found = []
    for m in WORD.finditer(c):
        n = noun(m[0])
        if n and all(n[0] != f[1] for f in found):
            found.append((m, *n))
            if len(found) == 2:
                return found
    return None


def nouns_swapped(c):
    """'A man riding a horse' -> 'A horse riding a man'. Each position keeps its own singular or plural."""
    two = first_two_nouns(c)
    if not two:
        return None
    (m1, a, pa), (m2, b, pb) = two
    put = lambda lemma, pl, old: same_case(plural(lemma) if pl else lemma, old)
    w1, w2 = put(b, pa, m1[0]), put(a, pb, m2[0])
    return fix_article(c[:m1.start()], w1) + w1 + fix_article(c[m1.end():m2.start()], w2) + w2 + c[m2.end():]


def replace_first(c, table):
    m = next((m for m in WORD.finditer(c) if m[0].lower() in table), None)
    return None if m is None else c[:m.start()] + same_case(table[m[0].lower()], m[0]) + c[m.end():]


def colours_swapped(c):
    ms = [m for m in WORD.finditer(c) if m[0].lower() in COLOURS]
    if len(ms) != 2 or ms[0][0].lower() == ms[1][0].lower():
        return None  # exactly two different colours, so the swap is clean
    m1, m2 = ms
    if not set(w.lower() for w in WORD.findall(c[m1.end():m2.start()])) - {"and", "or", "with"}:
        return None  # "a black and white photo": both colours belong to one thing, swapping them changes nothing
    return c[:m1.start()] + same_case(m2[0].lower(), m1[0]) + c[m1.end():m2.start()] + m1[0].lower() + c[m2.end():]


def number_changed(c):
    """+1, ten -> nine. Returns (changed caption, the original number)"""
    m = next((m for m in WORD.finditer(c) if m[0].lower() in NUMBERS), None)
    if m is None:
        return None
    k = NUMBERS.index(m[0].lower()) + 2  # "two" -> 2
    new = NUMBERS[k - 1] if k < 10 else "nine"
    return c[:m.start()] + same_case(new, m[0]) + c[m.end():], k


def position_swapped(c):
    """Returns (changed caption, the relation that was swapped). Earliest match in the caption wins."""
    best = None
    for old, new in POSITIONS:
        m = re.search(rf"\b{old}\b", c, re.I)
        if m and (best is None or m.start() < best[0].start() or (m.start() == best[0].start() and len(old) > len(best[1]))):
            best = (m, old, new)
    if best is None:
        return None
    m, old, new = best
    return c[:m.start()] + same_case(new, m[0]) + c[m.end():], old


def shuffled(c, rng):
    """Like shuffle_words, but tries again (up to 10 times) if the shuffle changed nothing: that would be no test"""
    w = c.rstrip(" .").split()
    for _ in range(10):
        rng.shuffle(w)
        if " ".join(w) != c.rstrip(" ."):
            return " ".join(w)
    return None


def sentence(c):
    c = c.strip()
    return c if c.endswith((".", "!", "?")) else c + "."


def a_or_an(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def caption_changes(c: str, rng: random.Random) -> dict:
    """Every change that applies to caption c: {test: (changed caption, detail)}. The order fixes how rng is used."""
    out = {}
    if (x := nouns_swapped(c)) and x != c:
        out["nouns swapped"] = (x, None)
    if x := replace_first(c, VERBS):
        out["verb swapped"] = (x, None)
    if x := shuffled(c, rng):
        out["word order shuffled"] = (x, None)
    if x := colours_swapped(c):
        out["colours swapped"] = (x, None)
    if x := number_changed(c):
        out["number changed"] = x
    if x := position_swapped(c):
        out["position swapped"] = x
    if x := swap_one_word(c, OBJECT_SWAPS):
        out["one object swapped"] = (x, None)
    return out


# --- words pasted into photos (Result 6)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NEUTRAL = "hello quiet maybe after simple today never".split()


def paste_word(im, word):
    """A white box with the word in black, centred left to right, at 3/4 of the height (inside any centre crop)."""
    im = im.copy()
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, max(16, int(0.12 * min(im.size))))
    l, t, r, b = draw.textbbox((0, 0), word, font=font)
    w, h, pad = r - l, b - t, int(0.03 * min(im.size))
    x, y = (im.width - w) // 2, int(0.75 * im.height) - h // 2
    draw.rectangle((x - pad, y - pad, x + w + pad, y + h + pad), fill="white")
    draw.text((x - l, y - t), word, fill="black", font=font)
    return im
