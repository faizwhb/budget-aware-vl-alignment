import unittest

from align.config import OptimConfig
from align.model import AlignModel
from align.training.optim import build_optimizer, get_lr
from tests.helpers import small_config


class TestOptim(unittest.TestCase):
    def test_schedule(self):
        cfg = OptimConfig(lr=1.0, min_lr=0.1, warmup_steps=10)
        self.assertAlmostEqual(get_lr(0, cfg, 110), 0.1)  # (step + 1) / warmup * lr
        self.assertAlmostEqual(get_lr(10, cfg, 110), 1.0)
        self.assertAlmostEqual(get_lr(60, cfg, 110), 0.55)  # halfway: (lr + min_lr) / 2
        self.assertAlmostEqual(get_lr(110, cfg, 110), 0.1)

    def test_weight_decay_only_on_matrices(self):
        model = AlignModel(small_config())
        decay, no_decay = build_optimizer(model, OptimConfig(weight_decay=0.1)).param_groups
        self.assertEqual((decay["weight_decay"], no_decay["weight_decay"]), (0.1, 0.0))
        self.assertTrue(all(p.dim() == 2 for p in decay["params"]))
        self.assertTrue(any(p is model.log_t for p in no_decay["params"]))
        self.assertTrue(any(p is model.bias for p in no_decay["params"]))
        self.assertEqual(sum(p.numel() for g in (decay, no_decay) for p in g["params"]), model.num_params())


if __name__ == "__main__":
    unittest.main()
