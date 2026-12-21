import tempfile
import unittest
from pathlib import Path

from align.config import Config, load_config, save_config


class TestConfig(unittest.TestCase):
    def test_shipped_config_lists_every_option_at_its_default(self):
        self.assertEqual(load_config("mlp"), Config())

    def test_overrides(self):
        cfg = load_config("mlp", ["optim.lr=3e-4", "train.seed=2", "train.captions=original+sv"])
        self.assertEqual((cfg.optim.lr, cfg.train.seed, cfg.train.captions), (3e-4, 2, "original+sv"))
        for bad in (["lr=1"], ["optim.speed=1"], ["train.seed=1.5"], ["model.head=mlp"]):
            with self.subTest(bad), self.assertRaises((ValueError, AssertionError)):
                load_config("mlp", bad)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config("mlp", ["train.seed=3"])
            save_config(cfg, Path(tmp) / "c.yaml")
            self.assertEqual(load_config(str(Path(tmp) / "c.yaml")), cfg)


if __name__ == "__main__":
    unittest.main()
