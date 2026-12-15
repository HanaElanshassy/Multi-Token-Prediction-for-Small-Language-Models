"""Greedy speculative decoding with a separate draft model (bonus task).

This is NOT multi-token prediction: the target model is an unchanged GPT-2 with
its normal single LM head, and the guesses come from a second, smaller model
(the draft) that shares the tokenizer. Method from Leviathan et al. (2023) and
Chen et al. (2023); we implement the greedy case.

One step of the loop:
  1. the draft model proposes `gamma` tokens greedily, one at a time (cheap)
  2. the target model scores all `gamma` proposals in ONE forward pass
  3. keep the longest prefix of proposals that equals the target's own greedy
     choice, then add one token from the target (the correction, or a bonus
     token if all proposals were accepted)
So every target forward pass produces between 1 and gamma + 1 tokens.

With greedy decoding the output is exactly the sequence the target model would
produce alone, because every kept token is the target's arg-max given the same
prefix. (On a GPU in FP16 the scores for several positions at once can differ
in the last bits from one-at-a-time scores, so a near-tie can very rarely flip;
the benchmark counts how often outputs differ.)

Both models keep a KV cache. After a step the caches are cut back (crop) to the
tokens that were accepted, so rejected guesses never stay in the cache.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _new_cache():
    from transformers import DynamicCache

    return DynamicCache()


def _crop(cache, keep):
    """Cut the cache back to its first `keep` tokens.

    A negative argument ("remove this many tokens from the end") works in both
    transformers 4.x and 5.x; a positive one means different things in the two.
    """
    extra = cache.get_seq_length() - keep
    if extra > 0:
        cache.crop(-extra)


@torch.no_grad()
def _forward(model, ids, cache):
    """Run `ids` [1, n] through the model on top of `cache`; return logits [n, V]."""
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return out.logits[0]


@dataclass
class GenStats:
    new_tokens: int = 0
    time_s: float = 0.0
    target_calls: int = 0          # forward passes of the big model
    draft_calls: int = 0
    proposed: int = 0              # draft tokens checked by the target
    accepted: int = 0              # draft tokens kept
    accepted_per_step: list = field(default_factory=list)

    @property
    def tokens_per_s(self):
        return self.new_tokens / self.time_s if self.time_s else 0.0

    @property
    def acceptance_rate(self):
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_target_call(self):
        return self.new_tokens / self.target_calls if self.target_calls else 0.0


@torch.no_grad()
def greedy_generate(model, input_ids, max_new_tokens, eos_token_id=None):
    """Baseline: normal greedy decoding with a KV cache, one token per forward pass.

    Written the same way as the speculative loop (same cache class, same
    forward call) so the only difference between the two is the method.
    """
    device = input_ids.device
    stats = GenStats()
    _sync(device)
    t0 = time.perf_counter()
    cache = _new_cache()
    logits = _forward(model, input_ids, cache)            # prefill
    stats.target_calls += 1
    ids = input_ids[0].tolist()
    nxt = int(logits[-1].argmax())
    for _ in range(max_new_tokens):
        ids.append(nxt)
        if (eos_token_id is not None and nxt == eos_token_id) or len(ids) - input_ids.size(1) >= max_new_tokens:
            break
        logits = _forward(model, torch.tensor([[nxt]], device=device), cache)
        stats.target_calls += 1
        nxt = int(logits[-1].argmax())
    _sync(device)
    stats.time_s = time.perf_counter() - t0
    out = ids[input_ids.size(1):]
    stats.new_tokens = len(out)
    return out, stats


@torch.no_grad()
def speculative_generate(target, draft, input_ids, max_new_tokens, gamma=4, eos_token_id=None):
    """Greedy speculative decoding. Returns (new token ids, GenStats).

    Invariant at the start of each step: `ids` holds every committed token and
    each cache holds keys/values for a prefix of `ids` (never for rejected
    guesses). The tokens not yet in a cache are fed on the next call.
    """
    if gamma < 1:
        raise ValueError("gamma must be >= 1")
    device = input_ids.device
    stats = GenStats()
    _sync(device)
    t0 = time.perf_counter()

    n_prompt = input_ids.size(1)
    ids = input_ids[0].tolist()
    t_cache, d_cache = _new_cache(), _new_cache()
    # prefill both models on the prompt except its last token
    if n_prompt > 1:
        _forward(target, input_ids[:, :-1], t_cache)
        _forward(draft, input_ids[:, :-1], d_cache)
        stats.target_calls += 1
        stats.draft_calls += 1

    done = False
    while not done:
        remaining = max_new_tokens - (len(ids) - n_prompt)
        g = min(gamma, max(remaining - 1, 0))   # no point guessing past the limit

        # ---- 1. draft proposes g tokens, greedily
        proposal = []
        if g > 0:
            feed = ids[d_cache.get_seq_length():]
            for _ in range(g):
                logits = _forward(draft, torch.tensor([feed], device=device), d_cache)
                stats.draft_calls += 1
                tok = int(logits[-1].argmax())
                proposal.append(tok)
                feed = [tok]

        # ---- 2. target checks them in one pass
        # feed = committed tokens not in the target cache (at least the last one) + proposal
        n_cached = t_cache.get_seq_length()
        feed = ids[n_cached:] + proposal
        logits = _forward(target, torch.tensor([feed], device=device), t_cache)
        stats.target_calls += 1
        # target's greedy choice after each of the last len(proposal)+1 tokens
        choice = logits[-(len(proposal) + 1):].argmax(-1).tolist()

        # ---- 3. accept the longest matching prefix, then one target token
        n_acc = 0
        while n_acc < len(proposal) and proposal[n_acc] == choice[n_acc]:
            n_acc += 1
        new = proposal[:n_acc] + [choice[n_acc]]
        stats.proposed += len(proposal)
        stats.accepted += n_acc
        stats.accepted_per_step.append(n_acc)

        for tok in new:
            ids.append(tok)
            if (eos_token_id is not None and tok == eos_token_id) or len(ids) - n_prompt >= max_new_tokens:
                done = True
                break

        # ---- 4. drop rejected guesses from both caches. Keep every committed
        # token except the newest one (it is fed at the start of the next step).
        keep = len(ids) - 1
        _crop(t_cache, keep)
        _crop(d_cache, keep)

    _sync(device)
    stats.time_s = time.perf_counter() - t0
    out = ids[n_prompt:]
    stats.new_tokens = len(out)
    return out, stats
