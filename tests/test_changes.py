import random
import unittest

from PIL import Image

from align.data import changes


class TestCaptionChanges(unittest.TestCase):
    def test_swap_changes_only_the_first_table_word(self):
        self.assertEqual(changes.swap_one_word("A dog chases a cat.", changes.OBJECT_SWAPS), "A cat chases a cat.")
        self.assertEqual(changes.swap_one_word("Two dogs on a sofa", changes.OBJECT_SWAPS), "Two cats on a sofa")
        self.assertIsNone(changes.swap_one_word("A view of the sea", changes.COLOUR_SWAPS))

    def test_shuffle_keeps_the_words(self):
        caption = "a man riding a horse on a beach."
        shuffled = changes.shuffle_words(caption, random.Random(0))
        self.assertEqual(sorted(shuffled.split()), sorted(caption.rstrip(".").split()))

    def test_typos_keep_letters_and_length(self):
        caption = "A black cat laying on top of a piece of luggage"
        changed = changes.typos(caption, random.Random(0))
        self.assertNotEqual(changed, caption)
        for old, new in zip(caption.split(), changed.split()):
            self.assertEqual(sorted(old), sorted(new))  # letters swapped, none added or lost

    def test_same_seed_same_change(self):
        caption = "A couple of hotdogs are on a plate"
        self.assertEqual(changes.typos(caption, random.Random(3)), changes.typos(caption, random.Random(3)))


class TestPhotoChanges(unittest.TestCase):
    def test_sizes(self):
        photo = Image.new("RGB", (100, 50), (200, 30, 30))
        self.assertEqual(changes.centre_crop(photo).size, (60, 30))
        for change in (changes.heavy_jpeg, changes.greyscale, changes.blur):
            self.assertEqual(change(photo).size, photo.size)
        hidden = changes.hide_box(photo, (10, 10, 20, 20))
        self.assertEqual(hidden.getpixel((15, 15)), (124, 116, 104))
        self.assertEqual(photo.getpixel((15, 15)), (200, 30, 30))  # the original is left alone


if __name__ == "__main__":
    unittest.main()
