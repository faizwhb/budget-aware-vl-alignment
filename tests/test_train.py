"""End-to-end test of scripts/train.py: a short CPU run on made-up pairs that can be aligned."""

import csv
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch

from align.config import load_config
from align.training.loss import siglip_loss
from align.training.trainer import train
from align.training.checkpoint import load_checkpoint, model_from_checkpoint
from tests.helpers import IMAGE_DIM, TEXT_DIM, write_split

ROOT = Path(__file__).resolve().parents[1]


class TestTrainScript(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.dir = Path(cls.tmp.name)
        write_split(cls.dir / "data/train", 2000, ("original", "sv"), seed=1)
        write_split(cls.dir / "data/val", 200, seed=2)

    def overrides(self, out_dir: Path, *extra: str) -> list[str]:
        return [f"train.data_dir={self.dir / 'data'}", f"train.out_dir={out_dir}", "train.device=cpu",
                f"model.image_dim={IMAGE_DIM}", f"model.text_dim={TEXT_DIM}", "model.embed_dim=16", "model.hidden_dim=64",
                "train.batch_size=64", "train.max_steps=300", "train.eval_interval=100", "optim.warmup_steps=10",
                "optim.lr=0.01", *extra]

    def train(self, out_dir: Path, *extra: str) -> subprocess.CompletedProcess:
        args = [a for a in extra if a.startswith("--")]
        cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--config", "mlp", *args,
               *self.overrides(out_dir, *(a for a in extra if not a.startswith("--")))]
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)

    def test_learns_to_align_unseen_pairs(self):
        out = self.dir / "run"
        result = self.train(out)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(out / "val.csv") as f:
            log = list(csv.DictReader(f))
        self.assertEqual([int(row["step"]) for row in log], [0, 100, 200, 299])
        with open(out / "train.csv") as f:
            diagnostics = list(csv.DictReader(f))
        self.assertEqual(len(diagnostics), 6)  # steps 0, 50, ..., 250
        self.assertGreater(float(diagnostics[-1]["batch_acc_t2i"]), float(diagnostics[0]["batch_acc_t2i"]))
        self.assertGreater(float(diagnostics[-1]["logit_match"]), float(diagnostics[-1]["logit_mismatch"]))
        self.assertTrue((out / "training.png").exists())
        self.assertGreater(float(log[-1]["t2i_R@1"]), 0.5)  # guessing among 200 pairs would give 0.005
        self.assertLess(float(log[-1]["loss"]), float(log[0]["loss"]))

        ckpt = load_checkpoint(out / "best.pt")
        model = model_from_checkpoint(ckpt)
        self.assertEqual(model(torch.randn(3, IMAGE_DIM), torch.randn(3, TEXT_DIM)).shape, (3, 3))
        self.assertEqual(ckpt["towers"]["image"], "facebook/dinov2-base")
        self.assertEqual(load_checkpoint(out / "ckpt.pt")["step"], 299)  # the latest step, for resuming

        again = self.train(out)  # must not silently replace a finished run
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("already exists", again.stderr)

    def test_resume_gives_exactly_the_same_run(self):
        """Crash an 80-step run after step 49, resume it: the weights must match a run that never stopped."""
        settings = ["train.max_steps=80", "train.eval_interval=20", "train.captions=original+sv"]  # two caption sets,
        whole, crashed = self.dir / "whole", self.dir / "crashed"                                # so the loader's randomness matters
        self.assertEqual(self.train(whole, *settings).returncode, 0)

        cfg = load_config("mlp", self.overrides(crashed, *settings))
        calls = 0

        def crash_at_step_50(logits):
            nonlocal calls
            calls += 1
            if calls == 51:
                raise KeyboardInterrupt
            return siglip_loss(logits)

        with mock.patch("align.training.trainer.siglip_loss", crash_at_step_50), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                train(cfg)
        self.assertEqual(load_checkpoint(crashed / "ckpt.pt")["step"], 40)  # the last save before the crash

        result = self.train(crashed, *settings, "train.init_from=resume")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("resuming from", result.stdout)
        self.assertNotIn("warning", result.stdout)
        a, b = (load_checkpoint(d / "ckpt.pt")["model"] for d in (whole, crashed))
        for name in a:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0, msg=name)
        with open(crashed / "val.csv") as f:  # steps 41-50 ran twice; only the rerun saved anything after step 40
            self.assertEqual([int(r["step"]) for r in csv.DictReader(f)], [0, 20, 40, 60, 79])

    def test_resume_refuses_a_different_model(self):
        out = self.dir / "changed"
        self.assertEqual(self.train(out, "train.max_steps=20").returncode, 0)
        result = self.train(out, "train.max_steps=40", "train.init_from=resume", "model.hidden_dim=32")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model config differs", result.stderr)

    def test_dry_run_writes_nothing(self):
        out = self.dir / "dry"
        result = self.train(out, "--dry_run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("params", result.stdout)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
