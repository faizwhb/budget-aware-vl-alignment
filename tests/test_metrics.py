import unittest

import torch
import torch.nn.functional as F

from align.metrics import recall_at_k


class TestRecall(unittest.TestCase):
    def test_perfect_and_worst(self):
        items = torch.eye(20)
        self.assertEqual(recall_at_k(items, items)["R@1"], 1.0)
        self.assertEqual(recall_at_k(-items, items), {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0})

    def test_counts_by_hand(self):
        items = torch.eye(3)
        queries = torch.tensor([[1.0, 0.5, 0.0],  # partner is item 0: ranked 1st
                                [0.9, 0.5, 0.1],  # partner is item 1: ranked 2nd
                                [0.9, 0.5, 0.1]])  # partner is item 2: ranked 3rd
        result = recall_at_k(queries, items, ks=(1, 2, 3))
        self.assertAlmostEqual(result["R@1"], 1 / 3, places=5)
        self.assertAlmostEqual(result["R@2"], 2 / 3, places=5)
        self.assertEqual(result["R@3"], 1.0)

    def test_chunks_do_not_change_the_result(self):
        g = torch.Generator().manual_seed(0)
        a, b = (F.normalize(torch.randn(50, 8, generator=g), dim=-1) for _ in range(2))
        self.assertEqual(recall_at_k(a, b, chunk=7), recall_at_k(a, b, chunk=50))


if __name__ == "__main__":
    unittest.main()
