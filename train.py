"""Fine-tune distilgpt2 as a base NTP, Standard MTP or Improved MTP model.

    python train.py --config configs/base.yaml
    python train.py --config configs/mtp.yaml
    python train.py --config configs/improved.yaml

Phase 2 runs override the seed and output folder from the command line, e.g.
    python train.py --config configs/improved.yaml --seed 43 --output_dir results/phase2/improved_s43
    python train.py --config configs/mtp.yaml --loss_weights 0.13 0.09 --run_name a1_fixed_learned

Quick smoke test (a few steps, small eval):
    python train.py --config configs/mtp.yaml --max_steps 10 --max_eval_batches 5 \
                    --output_dir results/smoke_mtp

Outputs in <output_dir>/:
    config.yaml      exact config used (after CLI overrides)
    data_stats.json  number of blocks/tokens per split + data fingerprint
    train_log.jsonl  one JSON line every `log_every` optimizer steps
    metrics.json     zero-shot / per-epoch / final val+test metrics,
                     training time, peak GPU memory, parameter counts
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time

import torch
import torch.nn as nn
import yaml
from torch.optim.lr_scheduler import LambdaLR
from transformers import get_scheduler

from data import build_dataloaders, build_datasets, dataset_stats
from evaluate import evaluate
from models import build_model, count_parameters
from utils import get_device, load_config, save_json, set_seed


def loss_weight_params(model):
    """The learnable loss-weight scalars s_i (empty list for base / Standard MTP)."""
    lv = getattr(model, "log_vars", None)
    return [lv] if lv is not None else []


def make_optimizer(model, cfg):
    """AdamW with weight decay on weight matrices only.

    Biases and LayerNorm weights are not decayed (standard practice for
    transformers: decaying them just pulls them toward 0 and hurts training).

    Improved MTP only: the loss-weight scalars s_i get their own group with a
    larger learning rate (`loss_weight_lr`, 1e-2) and no weight decay. With the
    model learning rate (5e-5) Adam could move each s_i by at most about
    1168 * 5e-5 = 0.06 over the whole run, so the weights would barely change.
    """
    special = {id(p) for p in loss_weight_params(model)}
    no_decay = set()
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            no_decay.update(id(p) for p in module.parameters())
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in special:
            continue
        if id(p) in no_decay or name.endswith("bias"):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": cfg["weight_decay"]},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if special:
        groups.append({"params": loss_weight_params(model), "weight_decay": 0.0,
                       "lr": cfg["loss_weight_lr"], "is_loss_weight": True})
    return torch.optim.AdamW(
        groups, lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"]
    )


def make_scheduler(optimizer, cfg, warmup_steps, total_steps):
    """Hugging Face linear warm-up/decay for the model weights (same as Phase 1).

    The loss-weight group (Improved MTP only) keeps a CONSTANT learning rate:
    the weights should be free to adapt during the whole run, not freeze when
    the model learning rate decays to 0.
    """
    sched = get_scheduler(cfg["lr_scheduler"], optimizer, warmup_steps, total_steps)
    for i, g in enumerate(optimizer.param_groups):
        if g.get("is_loss_weight"):
            sched.lr_lambdas[i] = lambda step: 1.0
            g["lr"] = sched.base_lrs[i]  # LambdaLR already set it to base_lr * warmup(0) = 0
    assert isinstance(sched, LambdaLR)
    return sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--num_epochs", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=None, help="cap optimizer steps (smoke test)")
    ap.add_argument("--max_eval_batches", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--loss_weights", type=float, nargs="+", default=None,
                    help="fixed weights (or initial weights for learned weighting)")
    ap.add_argument("--loss_weight_lr", type=float, default=None)
    ap.add_argument("--save_model", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, {
        "output_dir": args.output_dir, "num_epochs": args.num_epochs, "seed": args.seed,
        "run_name": args.run_name, "loss_weights": args.loss_weights,
        "loss_weight_lr": args.loss_weight_lr, "save_model": True if args.save_model else None,
    })
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    set_seed(cfg["seed"])
    device = get_device()
    use_amp = bool(cfg["fp16"]) and device.type == "cuda"
    print(f"device={device}  fp16={use_amp}")

    # ------------------------------------------------------------------ data
    lm, tokenizer = build_datasets(cfg)
    loaders = build_dataloaders(cfg, lm)
    stats = dataset_stats(lm)
    save_json(stats, os.path.join(out_dir, "data_stats.json"))
    print("data:", json.dumps(stats))

    # ------------------------------------------------------------------ model
    model = build_model(cfg).to(device)
    params = count_parameters(model)
    print("params:", params)

    metrics = {
        "run_name": cfg["run_name"],
        "model_type": cfg["model_type"],
        "seed": cfg["seed"],
        "params": params,
        "data_stats": stats,
        "env": {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    }

    if cfg.get("eval_zero_shot"):
        print("zero-shot evaluation (before fine-tuning)...")
        metrics["zero_shot_val"] = evaluate(
            model, loaders["validation"], device, cfg["fp16"], args.max_eval_batches
        )
        print("zero-shot val:", metrics["zero_shot_val"])

    # ------------------------------------------------------------------ optim
    accum = cfg["grad_accum_steps"]
    steps_per_epoch = math.ceil(len(loaders["train"]) / accum)
    total_steps = steps_per_epoch * cfg["num_epochs"]
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(cfg["warmup_ratio"] * total_steps)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"optimizer steps: {total_steps} (warmup {warmup_steps}), "
          f"effective batch = {cfg['batch_size']} x {accum} = {cfg['batch_size'] * accum}")

    # ------------------------------------------------------------------ train
    log_path = os.path.join(out_dir, "train_log.jsonl")
    log_f = open(log_path, "w")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # gradient clipping only on the model weights, not on the s_i scalars, so the
    # trunk/heads are clipped exactly as in Standard MTP
    lw_ids = {id(p) for p in loss_weight_params(model)}
    clip_params = [p for p in model.parameters() if id(p) not in lw_ids]

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step, train_time, done = 0, 0.0, False
    train_peak, train_peak_reserved = 0, 0
    window = {}  # running sums of loss components between log lines
    window_n = 0
    metrics["val_per_epoch"] = []
    t_start = time.time()

    for epoch in range(cfg["num_epochs"]):
        n_micro = len(loaders["train"])
        for micro, batch in enumerate(loaders["train"]):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
            # divide so that the accumulated gradient is the MEAN over `accum` micro-batches
            scaler.scale(out["loss"] / accum).backward()

            for k in ("loss", "ce1", "ce2"):
                if k in out:
                    window[k] = window.get(k, 0.0) + out[k].item()
            window_n += 1

            if (micro + 1) % accum == 0 or (micro + 1) == n_micro:
                scaler.unscale_(optimizer)  # so clipping sees the real gradient norm
                grad_norm = torch.nn.utils.clip_grad_norm_(clip_params, cfg["max_grad_norm"])
                scaler.step(optimizer)       # skipped automatically if grads are inf/nan
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % cfg["log_every"] == 0 or opt_step == total_steps:
                    rec = {
                        "step": opt_step,
                        "epoch": epoch + (micro + 1) / n_micro,
                        "lr": scheduler.get_last_lr()[0],
                        "grad_norm": float(grad_norm),
                        **{k: v / window_n for k, v in window.items()},
                        "elapsed_s": time.time() - t_start,
                    }
                    if hasattr(model, "head_weights"):
                        rec["head_weights"] = [round(float(w), 6) for w in model.head_weights()]
                    if loss_weight_params(model):
                        rec["log_vars"] = [round(float(x), 6) for x in model.log_vars.detach()]
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(" | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                     for k, v in rec.items()))
                    window, window_n = {}, 0

                if opt_step >= total_steps:
                    done = True
                    break

        # ---- end of epoch: validation (excluded from training time AND peak memory) ----
        if device.type == "cuda":
            torch.cuda.synchronize()
            train_peak = max(train_peak, torch.cuda.max_memory_allocated())
            train_peak_reserved = max(train_peak_reserved, torch.cuda.max_memory_reserved())
        train_time += time.time() - t_start
        val = evaluate(model, loaders["validation"], device, cfg["fp16"], args.max_eval_batches)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        val["epoch"] = epoch + 1
        metrics["val_per_epoch"].append(val)
        print(f"epoch {epoch + 1} val:", val)
        t_start = time.time()
        if done:
            break

    log_f.close()
    metrics["train_time_s"] = train_time
    metrics["optimizer_steps"] = opt_step
    if hasattr(model, "head_weights"):
        metrics["loss_weighting"] = model.loss_weighting
        metrics["final_head_weights"] = [float(w) for w in model.head_weights()]
        if loss_weight_params(model):
            metrics["final_log_vars"] = [float(x) for x in model.log_vars.detach()]
            # raw exp(-s_i) (before any normalisation), used to set up ablation A1
            metrics["final_raw_weights"] = [float(w) for w in torch.exp(-model.log_vars.detach())]
    if device.type == "cuda":
        metrics["peak_gpu_mem_allocated_MB"] = train_peak / 2**20
        metrics["peak_gpu_mem_reserved_MB"] = train_peak_reserved / 2**20

    # ------------------------------------------------------------------ final eval
    metrics["final_val"] = metrics["val_per_epoch"][-1]
    metrics["final_test"] = evaluate(model, loaders["test"], device, cfg["fp16"], args.max_eval_batches)
    print("final test:", metrics["final_test"])
    save_json(metrics, os.path.join(out_dir, "metrics.json"))

    if cfg.get("save_model"):
        model.save(os.path.join(out_dir, "model"))
        tokenizer.save_pretrained(os.path.join(out_dir, "model"))
    print(f"done. results in {out_dir}/")


if __name__ == "__main__":
    main()
