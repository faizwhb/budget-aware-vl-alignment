import unittest

import torch
import torch.nn.functional as F

from align.model import AlignModel
from align.training.diagnostics import batch_stats, effective_rank, embedding_stats, grad_norms
from tests.helpers import IMAGE_DIM, TEXT_DIM, small_config


class TestDiagnostics(unittest.TestCase):
    def test_grad_norm_parts_add_up_to_what_clipping_sees(self):
        model = AlignModel(small_config())
        model(torch.randn(6, IMAGE_DIM), torch.randn(6, TEXT_DIM)).square().sum().backward()
        norms = grad_norms(model)
        clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9).item()
        self.assertAlmostEqual(norms["grad_norm_total"] / clipped, 1.0, places=5)  # relative: the norm can be large

    def test_batch_stats(self):
        logits = torch.tensor([[5.0, 1.0, 0.0],
                               [2.0, 1.0, 0.0],  # image 1 prefers text 0: wrong
                               [0.0, 0.0, 3.0]])
        stats = batch_stats(logits)
        self.assertAlmostEqual(stats["logit_match"], 3.0)
        self.assertAlmostEqual(stats["logit_mismatch"], 0.5)
        self.assertAlmostEqual(stats["batch_acc_i2t"], 2 / 3)
        self.assertAlmostEqual(stats["batch_acc_t2i"], 2 / 3)  # text 1's best image is image 0 or 1: tie goes to 0

    def test_effective_rank(self):
        self.assertAlmostEqual(effective_rank(torch.eye(8) - 1 / 8 + torch.eye(8)), 7.0, places=3)  # centred: 7 directions
        line = torch.randn(100, 1) @ torch.randn(1, 8)
        self.assertAlmostEqual(effective_rank(line), 1.0, places=3)

    def test_modality_gap(self):
        x = F.normalize(torch.randn(500, 8, generator=torch.Generator().manual_seed(0)), dim=-1)
        self.assertLess(embedding_stats(x, x)["modality_gap"], 1e-6)
        shifted = F.normalize(x + 3 * torch.eye(8)[0], dim=-1)  # every text pushed the same way
        self.assertGreater(embedding_stats(x, shifted)["modality_gap"], 0.5)


if __name__ == "__main__":
    unittest.main()
