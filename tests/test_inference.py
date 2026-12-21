"""Inference logic, with stand-ins for the two large encoders."""

import unittest

import torch

from align.inference import AlignInference
from align.model import AlignModel
from tests.helpers import small_config


class TestInference(unittest.TestCase):
    def setUp(self):
        self.inf = AlignInference(AlignModel(small_config(image_dim=8, text_dim=8, embed_dim=8)), device="cpu")
        self.inf.model.text_head.load_state_dict(self.inf.model.image_head.state_dict())  # same input -> same embedding
        features = dict(zip(["dog", "cat", "car"], torch.randn(3, 8, generator=torch.Generator().manual_seed(0))))
        self.inf.image_encoder = lambda images: torch.stack([features[x] for x in images])
        self.inf.text_encoder = lambda texts: torch.stack([features[t.removeprefix("a photo of a ").rstrip(".")] for t in texts])

    def test_search_ranks_the_match_first(self):
        results = self.inf.search("cat", ["dog", "cat", "car"], top_k=2)
        self.assertEqual(results[0][0], "cat")
        self.assertAlmostEqual(results[0][1], 1.0, places=5)
        self.assertEqual(len(results), 2)

    def test_classify(self):
        probs = self.inf.classify("car", ["dog", "cat", "car"])
        self.assertEqual(max(probs, key=probs.get), "car")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)


class TestTowerCheck(unittest.TestCase):
    def test_refuses_heads_trained_on_other_towers(self):
        from align.training.checkpoint import model_from_checkpoint
        model = AlignModel(small_config())
        ckpt = {"model": model.state_dict(), "model_config": vars(model.config), "towers": {"image": "facebook/dinov2-large", "text": "x"}}
        with self.assertRaises(ValueError):
            model_from_checkpoint(ckpt)


if __name__ == "__main__":
    unittest.main()
