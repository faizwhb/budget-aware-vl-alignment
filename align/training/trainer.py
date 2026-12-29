"""The training loop: load saved features, train the two MLPs with the SigLIP loss, validate, save checkpoints.

Writes to train.out_dir:
    train.csv    every train.log_interval steps: loss, learning rate, gradient norms, logits, in-batch accuracy, speed
    val.csv      every train.eval_interval steps: validation loss, recall, modality gap, embedding rank
    training.png all of the above as plots, redrawn at every validation step
    best.pt      best validation recall so far
    ckpt.pt      latest validation step, for resuming
(align/training/diagnostics.py explains what each diagnostic is for.)
"""

import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from align.config import Config, save_config
from align.data import PairLoader
from align.metrics import evaluate
from align.plotting import plot_runs
from align.model import AlignConfig, AlignModel
from align.training.checkpoint import load_checkpoint, save_checkpoint
from align.training.diagnostics import batch_stats, grad_norms, weight_norms
from align.training.loss import siglip_loss
from align.training.optim import build_optimizer, get_lr


class TrainingError(Exception):
    """A problem with the run's setup or a diverged run; the message says what to change."""


class CsvLog:
    """A CSV file whose columns come from the first row written. Appends when resuming."""

    def __init__(self, path: Path, append: bool):
        self.append = append and path.exists()
        self.file = open(path, "a" if self.append else "w", newline="")
        self.writer = None

    def write(self, row: dict):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            if not self.append:
                self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def train(cfg: Config):
    mc, oc, tc = cfg.model, cfg.optim, cfg.train
    out_dir = Path(tc.out_dir)
    ckpt_path = out_dir / "ckpt.pt"
    if tc.init_from == "scratch" and ckpt_path.exists() and not tc.overwrite:
        raise TrainingError(f"{ckpt_path} already exists. Pick another train.out_dir, resume with "
                            f"train.init_from=resume, or replace it with train.overwrite=true.")
    if tc.init_from == "resume" and not ckpt_path.exists():
        raise TrainingError(f"nothing to resume: {ckpt_path} does not exist")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    torch.manual_seed(tc.seed)

    # data: features the frozen towers produced earlier, so no tower runs during training
    data_dir = Path(tc.data_dir)
    train_loader = PairLoader(data_dir / "train", tc.batch_size, tc.captions.split("+"), tc.rows, tc.seed, tc.device, tc.text_encoder)
    val_image, val_text = PairLoader(data_dir / "val", tc.batch_size, device=tc.device, text_encoder=tc.text_encoder).all_pairs()
    if val_text.shape[1] != mc.text_dim:
        raise TrainingError(f"{tc.text_encoder} gives {val_text.shape[1]} numbers per caption; set model.text_dim={val_text.shape[1]}")

    # model + optimizer
    model = AlignModel(mc).to(tc.device)
    optimizer = build_optimizer(model, oc)
    start_step, best_recall = 0, -1.0
    if tc.init_from == "resume":
        ckpt = load_checkpoint(ckpt_path, tc.device)
        if AlignConfig(**ckpt["model_config"]) != mc:
            raise TrainingError(f"model config differs from the checkpoint's:\n  checkpoint: {ckpt['model_config']}\n"
                                f"  config:     {asdict(mc)}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        train_loader.load_state_dict(ckpt["loader"])
        torch.set_rng_state(ckpt["torch_rng"])
        start_step, best_recall = ckpt["step"] + 1, ckpt["best_recall"]
        print(f"resuming from {ckpt_path} at step {start_step}")
        if ckpt["config"]["train"]["max_steps"] != tc.max_steps:
            print("warning: train.max_steps differs from the checkpoint's, so the rest of the learning-rate "
                  "schedule differs from the original run")
    if start_step >= tc.max_steps:
        raise TrainingError(f"the run already reached step {start_step - 1}; raise train.max_steps to continue it")

    epochs = tc.max_steps * tc.batch_size / len(train_loader)
    print(f"model: {model.num_params() / 1e6:.2f}M params")
    print(f"train pairs: {len(train_loader):,} | val pairs: {len(val_image):,} | batch: {tc.batch_size:,} | "
          f"{tc.max_steps:,} steps ({epochs:.1f} epochs)")

    resume = tc.init_from == "resume"
    train_log, val_log = CsvLog(out_dir / "train.csv", resume), CsvLog(out_dir / "val.csv", resume)
    window_start, window_steps = time.time(), 0
    model.train()
    try:
        for step in range(start_step, tc.max_steps):
            # --- one optimizer step ---
            lr = get_lr(step, oc, tc.max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            image, text = train_loader.get_batch()  # (B, image_dim), (B, text_dim)
            logits = model(image, text)  # (B, B)
            loss = siglip_loss(logits)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norms = grad_norms(model) if step % tc.log_interval == 0 else None  # before clipping changes them
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), oc.grad_clip).item()
            optimizer.step()
            window_steps += 1

            if not math.isfinite(loss.item()):
                raise TrainingError(f"loss became {loss.item()} at step {step}: training diverged. Try a lower optim.lr.")

            # --- training diagnostics ---
            if norms is not None:
                pairs_per_second = window_steps * tc.batch_size / (time.time() - window_start)
                train_log.write({"step": step, "lr": lr, "loss": loss.item(), **norms, "clipped": int(total_norm > oc.grad_clip),
                                 **batch_stats(logits), "temperature": model.log_t.exp().item(), "bias": model.bias.item(),
                                 **weight_norms(model), "pairs_per_second": round(pairs_per_second)})
                window_start, window_steps = time.time(), 0

            # --- validate + checkpoint ---
            if step % tc.eval_interval == 0 or step == tc.max_steps - 1:
                val = evaluate(model, val_image, val_text, tc.batch_size)
                val_log.write({"step": step, "pairs_seen": (step + 1) * tc.batch_size, **val})
                print(f"step {step:6d} | loss {loss.item():.4f} | val loss {val['loss']:.4f} | "
                      f"val R@1 image->text {val['i2t_R@1']:.1%}, text->image {val['t2i_R@1']:.1%} | "
                      f"grad norm {total_norm:.2f} | t {model.log_t.exp().item():.1f} | b {model.bias.item():.1f} | "
                      f"gap {val['modality_gap']:.2f} | lr {lr:.1e}", flush=True)

                # keep the step that searches best, averaged over both directions
                recall = (val["i2t_R@1"] + val["t2i_R@1"]) / 2
                if recall > best_recall:
                    best_recall = recall
                    save_checkpoint(out_dir / "best.pt", model, step, val, cfg)
                save_checkpoint(ckpt_path, model, step, val, cfg, optimizer=optimizer.state_dict(),
                                loader=train_loader.state_dict(), best_recall=best_recall, torch_rng=torch.get_rng_state())
                plot_runs([out_dir], out_dir / "training.png")
    finally:
        train_log.close()
        val_log.close()

    print(f"done: best val R@1 {best_recall:.1%} -> {out_dir}/best.pt")
