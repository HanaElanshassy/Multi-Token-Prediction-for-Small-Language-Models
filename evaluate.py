"""Evaluation (Phase 1, part D).

Evaluation uses only head 1 (the next-token head) for both models, so the base
model and the MTP model are judged on exactly the same task.

Metrics (all token-level, over valid positions only):
    val_loss   = sum of per-token NLL / number of valid tokens
    perplexity = exp(val_loss)          (= exp(total NLL / total tokens))
    top1_acc   = #(argmax(logits_t) == token_{t+1}) / number of valid tokens

Extra metrics for MTP models (not used to rank the models on next-token quality):
    head2_top1_acc     = #(argmax(head2_t) == token_{t+2}) / valid (t, t+2) pairs
    head2_accept_rate  = how often the head-2 draft for token t+2 equals what
                         head 1 predicts at position t+1 (teacher-forced).
                         This is the acceptance rate a greedy self-speculative
                         decoder would see if head 2 drafted one token, so
                         1 + accept_rate approximates the tokens produced per
                         forward pass. It is an approximation: during real
                         generation token t+1 is the model's own output, here
                         it is the reference token.

We accumulate SUMS over the whole split and divide once at the end. Averaging
per-batch means instead would be wrong whenever batches have different numbers
of valid tokens (e.g. the last smaller batch, or padded batches).
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F

from models import IGNORE_INDEX, shift_for_head


@torch.no_grad()
def evaluate(model, loader, device, fp16: bool = True, max_batches: int | None = None):
    model.eval()
    use_amp = fp16 and device.type == "cuda"
    nll_sum, correct, n_tokens = 0.0, 0, 0
    head2_correct, head2_tokens, head2_accept = 0, 0, 0
    t0 = time.time()
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask)

        # ---- head 1 (the one we report) ----
        pred, tgt = shift_for_head(out["logits"], input_ids, attention_mask, k=1)
        valid = tgt != IGNORE_INDEX
        nll_sum += F.cross_entropy(
            pred.float().reshape(-1, pred.size(-1)),
            tgt.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        ).item()
        correct += ((pred.argmax(-1) == tgt) & valid).sum().item()
        n_tokens += valid.sum().item()

        # ---- head 2 accuracy (extra info only, MTP model) ----
        if "head2_logits" in out:
            p2, t2 = shift_for_head(out["head2_logits"], input_ids, attention_mask, k=2)
            v2 = t2 != IGNORE_INDEX
            draft = p2.argmax(-1)                                   # [B, T-2], guess for t+2
            head2_correct += ((draft == t2) & v2).sum().item()
            head2_tokens += v2.sum().item()
            # head 1 at position t+1 also predicts token t+2
            verify = out["logits"][:, 1 : 1 + draft.size(1), :].argmax(-1)
            head2_accept += ((draft == verify) & v2).sum().item()

    loss = nll_sum / max(n_tokens, 1)
    res = {
        "loss": loss,
        "perplexity": math.exp(loss),
        "top1_acc": correct / max(n_tokens, 1),
        "num_tokens": n_tokens,
        "eval_time_s": time.time() - t0,
    }
    if head2_tokens:
        res["head2_top1_acc"] = head2_correct / head2_tokens
        res["head2_accept_rate"] = head2_accept / head2_tokens
    model.train()
    return res


if __name__ == "__main__":
    # Zero-shot evaluation of the pretrained model, e.g.
    #   python evaluate.py --config configs/base.yaml --split validation
    from data import build_dataloaders, build_datasets
    from models import build_model
    from utils import get_device, load_config, set_seed

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--max_batches", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    lm, _ = build_datasets(cfg)
    loaders = build_dataloaders(cfg, lm)
    model = build_model(cfg).to(device)
    print(evaluate(model, loaders[args.split], device, cfg["fp16"], args.max_batches))
