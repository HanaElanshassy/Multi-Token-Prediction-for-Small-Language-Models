"""Tests for the bonus: greedy speculative decoding with a separate draft model.

Tiny random GPT-2 models on CPU in float32, so greedy outputs must match exactly.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonus.speculative import greedy_generate, speculative_generate  # noqa: E402

V = 60


def tiny(seed, layers=2, d=32):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=V, n_positions=256, n_embd=d, n_layer=layers, n_head=2,
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return GPT2LMHeadModel(cfg).eval()


def prompt(n=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (1, n), generator=g)


def no_cache_greedy(model, ids, n):
    """Reference without any KV cache: re-run the full sequence every step."""
    ids = ids.clone()
    out = []
    with torch.no_grad():
        for _ in range(n):
            nxt = model(ids).logits[0, -1].argmax().item()
            out.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    return out


def test_baseline_greedy_matches_no_cache_reference():
    target = tiny(1, layers=3)
    p = prompt()
    out, st = greedy_generate(target, p, 30)
    assert out == no_cache_greedy(target, p, 30)
    assert st.new_tokens == 30 and st.target_calls == 30


@pytest.mark.parametrize("gamma", [1, 2, 4, 7])
@pytest.mark.parametrize("n_prompt", [1, 7])
def test_speculative_output_equals_target_greedy(gamma, n_prompt):
    target, draft = tiny(1, layers=3), tiny(2, layers=1)    # different models
    p = prompt(n_prompt)
    ref = no_cache_greedy(target, p, 40)
    out, st = speculative_generate(target, draft, p, 40, gamma=gamma)
    assert out == ref
    assert st.new_tokens == 40


def test_same_draft_and_target_accepts_everything():
    target = tiny(3)
    p = prompt()
    out, st = speculative_generate(target, target, p, 41, gamma=4)
    assert out == no_cache_greedy(target, p, 41)
    assert st.acceptance_rate == 1.0
    # every full step gives gamma + 1 tokens: prefill + ceil(41 / 5) checking passes
    assert st.target_calls == 1 + 9


def test_bad_draft_still_correct_and_one_token_per_call():
    target = tiny(4, layers=3)
    p = prompt()

    class AntiDraft(torch.nn.Module):
        """Always proposes a token the target will not choose."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, past_key_values=None, use_cache=True):
            out = self.m(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)
            logits = torch.zeros_like(out.logits)
            logits[..., :] = -1e9
            logits[..., 0] = 0.0          # always propose token 0
            out.logits = logits
            return out

    # make sure the target never picks token 0 (zero logit while the others are random)
    with torch.no_grad():
        target.lm_head.weight[0].zero_()
        target.transformer.wte.weight[0].zero_()
    ref = no_cache_greedy(target, p, 20)
    assert 0 not in ref
    out, st = speculative_generate(target, AntiDraft(tiny(5)), p, 20, gamma=3)
    assert out == ref
    assert st.accepted == 0
    assert st.tokens_per_target_call <= 1.0


def test_respects_max_new_tokens_and_eos():
    target, draft = tiny(6), tiny(6)
    p = prompt()
    for n in (1, 2, 5, 13):
        out, _ = speculative_generate(target, draft, p, n, gamma=4)
        assert len(out) == n
    ref = no_cache_greedy(target, p, 30)
    eos = ref[9]
    first = ref.index(eos)
    out, _ = speculative_generate(target, draft, p, 30, gamma=4, eos_token_id=eos)
    assert out == ref[: first + 1]
    out_b, _ = greedy_generate(target, p, 30, eos_token_id=eos)
    assert out_b == ref[: first + 1]


def test_invalid_gamma():
    with pytest.raises(ValueError):
        speculative_generate(tiny(0), tiny(0), prompt(), 5, gamma=0)
