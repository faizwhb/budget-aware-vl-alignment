import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from align.data import PairLoader
from align.data.prepare import encode_captions, pack_pieces
from tests.helpers import write_split


class TestLoader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def numbered_split(self, n: int, names=("original",)) -> Path:
        """Row i holds the number i, so we can see which rows a batch contains. Caption set k adds 1000 * k."""
        np.save(self.dir / "image.npy", np.arange(n, dtype=np.float16)[:, None])
        for k, name in enumerate(names):
            np.save(self.dir / f"text_{name}.npy", np.arange(n, dtype=np.float16)[:, None] + 1000 * k)
        return self.dir

    def test_pairs_stay_together_and_epochs_use_every_row_once(self):
        loader = PairLoader(self.numbered_split(12), batch_size=4)
        for _ in range(3):  # three epochs of three batches
            seen = []
            for _ in range(3):
                image, text = loader.get_batch()
                torch.testing.assert_close(image, text)
                seen += image[:, 0].tolist()
            self.assertEqual(sorted(seen), list(range(12)))

    def test_mixes_caption_sets(self):
        loader = PairLoader(self.numbered_split(200, ("original", "sv")), 200, ["original", "sv"])
        image, text = loader.get_batch()
        offset = (text - image)[:, 0]
        self.assertEqual(set(offset.tolist()), {0.0, 1000.0})  # right row, either caption set
        self.assertTrue(60 < (offset == 0).sum() < 140)

    def test_row_subset_and_seed(self):
        split = self.numbered_split(50)
        np.save(self.dir / "rows.npy", np.array([3, 7, 11, 40]))
        loader = PairLoader(split, 4, rows=str(self.dir / "rows.npy"))
        self.assertEqual(loader.get_batch()[0][:, 0].tolist(), [3, 7, 11, 40])
        a, b, c = (PairLoader(split, 8, seed=s).get_batch()[0].tolist() for s in (1, 1, 2))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class TestPrepare(unittest.TestCase):
    def test_pack_then_encode_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pieces = []
            for p, keys in enumerate((["a", "b"], ["c"])):
                pieces.append(tmp / f"piece{p}.pt")
                torch.save({"image": torch.full((len(keys), 4), float(p), dtype=torch.float16), "keys": keys,
                            "captions": [f"photo\n of {k} " for k in keys]}, pieces[-1])
            pack_pieces(pieces, tmp / "train", {"a": ["a1", "a2", "a3"], "c": ["c1", "c2", "c3"]})

            train = tmp / "train"
            self.assertEqual(np.load(train / "image.npy")[:, 0].tolist(), [0, 0, 1])
            self.assertEqual((train / "keys.txt").read_text(), "a\nb\nc\n")
            self.assertEqual((train / "captions_original.txt").read_text(), "photo of a\nphoto of b\nphoto of c\n")
            self.assertEqual((train / "captions_sv.txt").read_text(), "a2\n\nc2\n")  # b has no DreamLIP caption

            def fails_on_c(texts):
                if "c2" in texts:
                    raise KeyboardInterrupt
                return torch.ones(len(texts), 768)

            with self.assertRaises(KeyboardInterrupt):  # stopped half-way ...
                encode_captions(train, "sv", fails_on_c, chunk=2)
            self.assertFalse((train / "text_sv.npy").exists())
            seen = []
            encode_captions(train, "sv", lambda texts: seen.extend(texts) or torch.full((len(texts), 768), 2.0), chunk=2)
            self.assertEqual(seen, ["c2"])  # ... and resumed without redoing the first part
            self.assertEqual(np.load(train / "text_sv.npy")[:, 0].tolist(), [1, 0, 2])  # the blank caption stays zero


if __name__ == "__main__":
    unittest.main()
