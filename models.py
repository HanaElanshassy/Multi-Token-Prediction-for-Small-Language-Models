"""Base (NTP) and Multi-Token-Prediction (MTP) language models (Phase 1, part B).

Both models share the exact same interface:

    out = model(input_ids=input_ids, attention_mask=attention_mask)   # [B, T] each

Base model returns  {"loss", "logits" [B,T,V], "ce1"}
MTP  model returns  {"loss", "logits" [B,T,V] (head 1), "head2_logits" [B,T,V],
                     "ce1", "ce2"}

Shifting convention
-------------------
Head k reads the hidden state at position t and predicts the token at t + k.
So for head k:
    predictions = logits[:, 0 : T-k]        (positions that HAVE a target)
    targets     = input_ids[:, k : T]       (the token k steps ahead)
For T = 128: head 1 is trained on 127 positions, head 2 on 126 positions.

Masking
-------
A (position, target) pair is valid only if BOTH the input position t and the
target position t+k are real tokens (attention_mask == 1). Invalid pairs get
target = -100, which F.cross_entropy ignores (ignore_index=-100).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -100


# --------------------------------------------------------------------------- #
# Shifting / masking / loss helpers (pure functions -> easy to unit-test)
# --------------------------------------------------------------------------- #
def shift_for_head(logits, input_ids, attention_mask, k: int):
    """Align head-k logits with the token k steps ahead.

    Returns
        pred:    [B, T-k, V]  logits at positions 0..T-k-1
        targets: [B, T-k]     input_ids at positions k..T-1, -100 where invalid
    """
    T = input_ids.size(1)
    if k < 1 or k >= T:
        raise ValueError(f"offset k={k} must be in [1, T-1] (T={T})")
    pred = logits[:, : T - k, :]
    targets = input_ids[:, k:].clone()
    if attention_mask is not None:
        valid = attention_mask[:, : T - k].bool() & attention_mask[:, k:].bool()
        targets[~valid] = IGNORE_INDEX
    return pred, targets


def head_cross_entropy(logits, input_ids, attention_mask, k: int):
    """Mean cross-entropy of head k over VALID positions only.

    Computed in float32 even under fp16 autocast for numerical stability
    (log-softmax over 50k classes can overflow/underflow in half precision).
    """
    pred, targets = shift_for_head(logits, input_ids, attention_mask, k)
    if (targets != IGNORE_INDEX).sum() == 0:  # e.g. a batch of only padding
        return pred.sum() * 0.0
    return F.cross_entropy(
        pred.float().reshape(-1, pred.size(-1)),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class BaseLM(nn.Module):
    """Plain causal LM (one next-token head). Wraps a HF GPT-2 style model."""

    def __init__(self, hf_model):
        super().__init__()
        self.lm = hf_model

    def hidden_states(self, input_ids, attention_mask):
        # self.lm.transformer = embeddings + transformer blocks + final LayerNorm
        out = self.lm.transformer(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state  # [B, T, D]

    def forward(self, input_ids, attention_mask=None):
        h = self.hidden_states(input_ids, attention_mask)
        logits = self.lm.lm_head(h)  # [B, T, V]
        ce1 = head_cross_entropy(logits, input_ids, attention_mask, k=1)
        return {"loss": ce1, "logits": logits, "ce1": ce1}

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.lm.save_pretrained(path)


class ExtraHead(nn.Module):
    """Small residual block that turns the trunk state h_t into a state for t+k.

        h' = h + W_out( GELU( W_in( LayerNorm(h) ) ) )

    W_out is initialised to ZERO, so at step 0  h' == h  and head 2 starts as an
    exact copy of head 1 (i.e. it starts from the pretrained lm_head, instead of
    from random noise). The output vocab projection is the SHARED lm_head
    (tied to the input embeddings), so head 2 adds only ~1.2M parameters.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc_in = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, h):
        return h + self.fc_out(F.gelu(self.fc_in(self.ln(h))))


LOSS_WEIGHTINGS = ("fixed", "uncertainty", "uncertainty_norm")


class MTPLM(BaseLM):
    """Shared trunk + k heads. Head 1 = original lm_head (offset +1).
    Head i (i >= 2) = ExtraHead block + shared lm_head (offset +i).

    How the head losses are combined (`loss_weighting`):

    * "fixed" (Standard MTP, Phase 1):
          loss = sum_i w_i * CE_i                 w_i given in the config
    * "uncertainty" (Improved MTP, Phase 2, Kendall et al. 2018):
          loss = sum_i exp(-s_i) * CE_i + 0.5 * sum_i s_i
      s_i = log(sigma_i^2) is one learnable scalar per head (self.log_vars),
      initialised to -log(w_i), so with w = (0.5, 0.5) the model starts exactly
      as Standard MTP. Head weight = exp(-s_i).
    * "uncertainty_norm" (ablation A2): the s_i are learned with the same
      objective as "uncertainty", but the trunk and heads only see the
      NORMALISED weights exp(-s_i) / sum_j exp(-s_j) (they sum to 1). This keeps
      the learned ratio between the heads but removes the change in overall
      loss scale. Implemented with detach():
          loss = sum_i stopgrad(w_i / sum w) * CE_i          -> model gradient
               + sum_i w_i * stopgrad(CE_i) + 0.5 * sum_i s_i -> gradient for s

    Only head 1 is used for evaluation / generation, so the model is a drop-in
    replacement for the base model at inference time.
    """

    def __init__(self, hf_model, num_heads: int = 2, loss_weights=(0.5, 0.5),
                 loss_weighting: str = "fixed"):
        super().__init__(hf_model)
        if num_heads < 2:
            raise ValueError("MTP needs at least 2 heads")
        if len(loss_weights) != num_heads:
            raise ValueError("need one loss weight per head")
        if loss_weighting not in LOSS_WEIGHTINGS:
            raise ValueError(f"loss_weighting must be one of {LOSS_WEIGHTINGS}")
        self.num_heads = num_heads
        self.loss_weights = [float(w) for w in loss_weights]
        self.loss_weighting = loss_weighting
        d = hf_model.config.n_embd
        self.extra_heads = nn.ModuleList([ExtraHead(d) for _ in range(num_heads - 1)])
        if loss_weighting != "fixed":
            # s_i = -log(w_i)  ->  exp(-s_i) = w_i at step 0. Kept in float32.
            init = torch.tensor([-math.log(w) for w in self.loss_weights], dtype=torch.float32)
            self.log_vars = nn.Parameter(init)
        else:
            self.log_vars = None

    def head_weights(self):
        """Weights the trunk/heads actually see for each CE_i (detached, float)."""
        if self.log_vars is None:
            return torch.tensor(self.loss_weights)
        w = torch.exp(-self.log_vars.detach().float())
        return w / w.sum() if self.loss_weighting == "uncertainty_norm" else w

    def combine_losses(self, ces):
        """Turn the list of per-head CEs into the training loss."""
        if self.log_vars is None:
            return sum(w * ce for w, ce in zip(self.loss_weights, ces))
        ce = torch.stack([c.float() for c in ces])
        s = self.log_vars.float()
        w = torch.exp(-s)
        if self.loss_weighting == "uncertainty":
            return (w * ce).sum() + 0.5 * s.sum()
        # uncertainty_norm
        w_norm = (w / w.sum()).detach()
        return (w_norm * ce).sum() + (w * ce.detach()).sum() + 0.5 * s.sum()

    def forward(self, input_ids, attention_mask=None):
        h = self.hidden_states(input_ids, attention_mask)
        out = {}
        ces = []
        for i in range(1, self.num_heads + 1):
            h_i = h if i == 1 else self.extra_heads[i - 2](h)
            logits_i = self.lm.lm_head(h_i)
            ce_i = head_cross_entropy(logits_i, input_ids, attention_mask, k=i)
            ces.append(ce_i)
            out["logits" if i == 1 else f"head{i}_logits"] = logits_i
            out[f"ce{i}"] = ce_i
        out["loss"] = self.combine_losses(ces)
        return out

    def save(self, path):
        super().save(path)
        torch.save(self.extra_heads.state_dict(), os.path.join(path, "extra_heads.pt"))
        if self.log_vars is not None:
            torch.save(self.log_vars.detach().cpu(), os.path.join(path, "log_vars.pt"))


def build_model(cfg: dict, hf_model=None):
    """Create the model described by a config. `hf_model` lets tests inject a
    tiny randomly-initialised GPT-2 instead of downloading distilgpt2."""
    if hf_model is None:
        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(cfg["model_name"])
    if cfg["model_type"] == "base":
        return BaseLM(hf_model)
    if cfg["model_type"] == "mtp":
        return MTPLM(hf_model, cfg["num_heads"], cfg["loss_weights"],
                     cfg.get("loss_weighting", "fixed"))
    raise ValueError(f"unknown model_type {cfg['model_type']}")


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
