import math
import unittest

import torch

from align.training.loss import matching_bias, siglip_loss


class TestSiglipLoss(unittest.TestCase):
    def test_matches_a_plain_loop(self):
        """The same loss written out one question at a time."""
        logits = torch.randn(5, 5, generator=torch.Generator().manual_seed(0))
        total = 0.0
        for i in range(5):
            for j in range(5):
                p_yes = 1 / (1 + math.exp(-logits[i, j].item()))
                total -= math.log(p_yes if i == j else 1 - p_yes)
        self.assertAlmostEqual(siglip_loss(logits).item(), total / 5, places=5)

    def test_right_answers_cost_less(self):
        right = 20 * torch.eye(4) - 10  # confident yes on the diagonal, confident no elsewhere
        self.assertLess(siglip_loss(right).item(), 0.01)
        self.assertGreater(siglip_loss(-right).item(), 10)

    def test_starting_bias_is_the_best_constant(self):
        """Before the model knows anything (all similarities 0), no other bias gives a lower loss."""
        B = 64
        best = siglip_loss(torch.full((B, B), matching_bias(B))).item()
        for other in (-10.0, matching_bias(B) - 0.5, matching_bias(B) + 0.5, 0.0):
            self.assertLess(best, siglip_loss(torch.full((B, B), other)).item())


if __name__ == "__main__":
    unittest.main()
