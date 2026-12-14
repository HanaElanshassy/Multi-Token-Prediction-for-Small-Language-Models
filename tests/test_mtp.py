"""Unit tests for shifting, masking, loss, gradient flow and evaluation.

They use a TINY randomly initialised GPT-2 (2 layers, 32-dim, vocab 50) so they
run in seconds on CPU and need no internet.   Run:  pytest -q
"""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import collate, group_texts  # noqa: E402
from evaluate import evaluate  # noqa: E402
from models import (  # noqa: E402
    IGNORE_INDEX,
    BaseLM,
    MTPLM,
    head_cross_entropy,
    shift_for_head,
)

V, T, B = 50, 10, 3


def tiny_gpt2(seed=0):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=V, n_positions=32, n_embd=32, n_layer=2, n_head=2,
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return GPT2LMHeadModel(cfg)


def batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (B, T), generator=g)
    return ids, torch.ones(B, T, dtype=torch.long)


# ----------------------------------------------------------------- 1. shifting
@pytest.mark.parametrize("k", [1, 2, 3])
def test_shift_targets_are_k_steps_ahead(k):
    ids = torch.arange(T).unsqueeze(0).repeat(B, 1)          # token at position t is t
    logits = torch.zeros(B, T, V)
    pred, tgt = shift_for_head(logits, ids, torch.ones_like(ids), k)
    assert pred.shape == (B, T - k, V)
    assert tgt.shape == (B, T - k)
    # position t must be paired with token t + k
    assert torch.equal(tgt[0], torch.arange(k, T))


def test_head1_and_head2_lengths():
    ids, mask = batch()
    _, t1 = shift_for_head(torch.zeros(B, T, V), ids, mask, 1)
    _, t2 = shift_for_head(torch.zeros(B, T, V), ids, mask, 2)
    assert t1.shape[1] == T - 1 and t2.shape[1] == T - 2


def test_invalid_k_raises():
    ids, mask = batch()
    with pytest.raises(ValueError):
        shift_for_head(torch.zeros(B, T, V), ids, mask, 0)


# ----------------------------------------------------------------- 2. masking
def test_padding_targets_are_ignored():
    ids, mask = batch()
    mask[0, -3:] = 0                                          # last 3 tokens are padding
    _, tgt1 = shift_for_head(torch.zeros(B, T, V), ids, mask, 1)
    _, tgt2 = shift_for_head(torch.zeros(B, T, V), ids, mask, 2)
    # head 1: targets at positions 7,8,9 are pad -> pairs (6->7),(7->8),(8->9) ignored
    assert (tgt1[0, -3:] == IGNORE_INDEX).all() and (tgt1[0, :-3] != IGNORE_INDEX).all()
    # head 2: pairs (5->7),(6->8),(7->9) ignored
    assert (tgt2[0, -3:] == IGNORE_INDEX).all() and (tgt2[0, :-3] != IGNORE_INDEX).all()
    # other rows untouched
    assert (tgt1[1:] != IGNORE_INDEX).all()


def test_left_padding_input_positions_are_ignored():
    ids, mask = batch()
    mask[0, :2] = 0                                           # left padding
    _, tgt2 = shift_for_head(torch.zeros(B, T, V), ids, mask, 2)
    assert (tgt2[0, :2] == IGNORE_INDEX).all()               # inputs 0,1 are pad


def test_loss_ignores_logits_at_padded_positions():
    ids, mask = batch()
    mask[0, -3:] = 0
    logits = torch.randn(B, T, V)
    l_before = head_cross_entropy(logits, ids, mask, 2)
    logits2 = logits.clone()
    logits2[0, -5:] = 1e3 * torch.randn(5, V)                 # garbage where it must not matter
    # positions 5..9 of row 0: inputs 5,6,7 have targets 7,8,9 (pad); 8,9 have no target
    assert torch.allclose(l_before, head_cross_entropy(logits2, ids, mask, 2))


def test_loss_equals_manual_mean_over_valid_tokens():
    ids, mask = batch()
    mask[1, -4:] = 0
    logits = torch.randn(B, T, V)
    k = 2
    total, n = 0.0, 0
    for b in range(B):
        for t in range(T - k):
            if mask[b, t] and mask[b, t + k]:
                total += -F.log_softmax(logits[b, t], -1)[ids[b, t + k]].item()
                n += 1
    assert math.isclose(head_cross_entropy(logits, ids, mask, k).item(), total / n, rel_tol=1e-5)


# ----------------------------------------------------------------- 3. models / loss
def test_base_ce1_matches_huggingface_loss():
    hf = tiny_gpt2()
    ids, mask = batch()
    ours = BaseLM(hf)(input_ids=ids, attention_mask=mask)
    ref = hf(input_ids=ids, attention_mask=mask, labels=ids).loss
    assert torch.allclose(ours["ce1"], ref, atol=1e-5)
    assert ours["logits"].shape == (B, T, V)


def test_mtp_outputs_and_weighted_loss():
    model = MTPLM(tiny_gpt2(), num_heads=2, loss_weights=[0.5, 0.5])
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    assert set(out) >= {"loss", "logits", "head2_logits", "ce1", "ce2"}
    assert out["logits"].shape == out["head2_logits"].shape == (B, T, V)
    assert torch.allclose(out["loss"], 0.5 * out["ce1"] + 0.5 * out["ce2"])
    assert torch.allclose(out["ce2"], head_cross_entropy(out["head2_logits"], ids, mask, 2))


def test_head2_starts_as_copy_of_head1():
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    assert torch.allclose(out["logits"], out["head2_logits"])


def test_mtp_head1_identical_to_base_with_same_weights():
    base, mtp = BaseLM(tiny_gpt2(seed=3)), MTPLM(tiny_gpt2(seed=3))
    ids, mask = batch()
    assert torch.allclose(base(input_ids=ids, attention_mask=mask)["logits"],
                          mtp(input_ids=ids, attention_mask=mask)["logits"], atol=1e-6)


# ----------------------------------------------------------------- 4. gradient flow
def _grads(model):
    return {n: (p.grad is not None and p.grad.abs().sum().item() > 0)
            for n, p in model.named_parameters()}


def test_gradient_flow_total_loss_reaches_everything():
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    model(input_ids=ids, attention_mask=mask)["loss"].backward()
    g = _grads(model)
    assert g["lm.transformer.wte.weight"]                     # shared embedding / lm_head
    assert g["lm.transformer.h.0.attn.c_attn.weight"]         # first trunk layer
    assert g["extra_heads.0.fc_out.weight"]                   # head 2 block
    for n, p in model.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), n


def test_ce1_does_not_touch_head2_but_ce2_does():
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    model(input_ids=ids, attention_mask=mask)["ce1"].backward()
    assert all(p.grad is None for p in model.extra_heads.parameters())

    model.zero_grad(set_to_none=True)
    model(input_ids=ids, attention_mask=mask)["ce2"].backward()
    assert _grads(model)["extra_heads.0.fc_out.weight"]
    assert _grads(model)["lm.transformer.h.0.attn.c_attn.weight"]   # CE2 trains the trunk too


def test_one_training_step_reduces_loss():
    torch.manual_seed(0)
    model = MTPLM(tiny_gpt2())
    ids, mask = batch()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    l0 = model(input_ids=ids, attention_mask=mask)["loss"]
    l0.backward()
    opt.step()
    l1 = model(input_ids=ids, attention_mask=mask)["loss"]
    assert l1.item() < l0.item()


# ----------------------------------------------------------------- 5. evaluation
def test_evaluate_uses_head1_only_and_counts_valid_tokens():
    base, mtp = BaseLM(tiny_gpt2(seed=5)), MTPLM(tiny_gpt2(seed=5))
    ids, mask = batch()
    mask[0, -2:] = 0
    loader = [{"input_ids": ids, "attention_mask": mask}]
    rb = evaluate(base, loader, torch.device("cpu"))
    rm = evaluate(mtp, loader, torch.device("cpu"))
    assert rb["num_tokens"] == B * (T - 1) - 2
    assert math.isclose(rb["loss"], rm["loss"], rel_tol=1e-6)    # same trunk + head 1
    assert math.isclose(rb["perplexity"], math.exp(rb["loss"]), rel_tol=1e-9)
    assert 0.0 <= rb["top1_acc"] <= 1.0 and "head2_top1_acc" in rm


def test_evaluate_is_token_weighted_not_batch_weighted():
    model = BaseLM(tiny_gpt2())
    ids, mask = batch()
    full = evaluate(model, [{"input_ids": ids, "attention_mask": mask}], torch.device("cpu"))
    split = evaluate(model, [{"input_ids": ids[:1], "attention_mask": mask[:1]},
                             {"input_ids": ids[1:], "attention_mask": mask[1:]}],
                     torch.device("cpu"))
    assert math.isclose(full["loss"], split["loss"], rel_tol=1e-6)


# ----------------------------------------------------------------- 6. data pipeline
def test_group_texts_makes_fixed_blocks_and_drops_remainder():
    ex = {"input_ids": [[1, 2, 3], [], [4, 5, 6, 7, 8], [9, 10]]}   # 10 tokens
    out = group_texts(ex, block_size=4)
    assert out["input_ids"] == [[1, 2, 3, 4], [5, 6, 7, 8]]       # 9,10 dropped
    assert out["attention_mask"] == [[1] * 4, [1] * 4]


def test_collate_shapes():
    ex = [{"input_ids": torch.arange(T), "attention_mask": torch.ones(T, dtype=torch.long)}
          for _ in range(B)]
    b = collate(ex)
    assert b["input_ids"].shape == b["attention_mask"].shape == (B, T)


def test_seeded_shuffle_is_reproducible():
    from torch.utils.data import DataLoader

    data = list(range(100))

    def order():
        g = torch.Generator().manual_seed(42)
        return [x.item() for b in DataLoader(data, batch_size=10, shuffle=True, generator=g) for x in b]

    assert order() == order()


# ----------------------------------------------------------------- 7. Phase 2: learned loss weights
def _cfg(**kw):
    cfg = {"learning_rate": 5e-5, "weight_decay": 0.01, "adam_betas": [0.9, 0.999],
           "adam_eps": 1e-8, "lr_scheduler": "linear", "loss_weight_lr": 1e-2}
    cfg.update(kw)
    return cfg


def test_fixed_weighting_has_no_extra_parameters():
    fixed = MTPLM(tiny_gpt2(), loss_weighting="fixed")
    learned = MTPLM(tiny_gpt2(), loss_weighting="uncertainty")
    assert fixed.log_vars is None
    n_fixed = sum(p.numel() for p in fixed.parameters())
    assert sum(p.numel() for p in learned.parameters()) == n_fixed + 2


def test_uncertainty_starts_as_standard_mtp():
    """s_i = ln 2 -> weights 0.5/0.5, and loss = 0.5 CE1 + 0.5 CE2 + 0.5 (s1 + s2)."""
    model = MTPLM(tiny_gpt2(), loss_weighting="uncertainty")
    assert torch.allclose(model.log_vars, torch.full((2,), math.log(2.0)))
    assert torch.allclose(model.head_weights(), torch.tensor([0.5, 0.5]))
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    expected = 0.5 * out["ce1"] + 0.5 * out["ce2"] + math.log(2.0)
    assert torch.allclose(out["loss"], expected, atol=1e-6)


def test_uncertainty_model_gradients_equal_standard_mtp_at_init():
    std = MTPLM(tiny_gpt2(seed=7), loss_weighting="fixed")
    unc = MTPLM(tiny_gpt2(seed=7), loss_weighting="uncertainty")
    unc.extra_heads.load_state_dict(std.extra_heads.state_dict())
    ids, mask = batch()
    std(input_ids=ids, attention_mask=mask)["loss"].backward()
    unc(input_ids=ids, attention_mask=mask)["loss"].backward()
    gs = dict(std.named_parameters())
    for n, p in unc.named_parameters():
        if n == "log_vars":
            continue
        assert (p.grad is None) == (gs[n].grad is None), n
        if p.grad is not None:
            assert torch.allclose(p.grad, gs[n].grad, atol=1e-6), n


def test_log_vars_gradient_matches_formula():
    """dL/ds_i = -exp(-s_i) * CE_i + 0.5  (non-zero, and no gradient leaks into CE)."""
    model = MTPLM(tiny_gpt2(), loss_weighting="uncertainty")
    ids, mask = batch()
    out = model(input_ids=ids, attention_mask=mask)
    out["loss"].backward()
    ce = torch.stack([out["ce1"], out["ce2"]]).detach()
    expected = -torch.exp(-model.log_vars.detach()) * ce + 0.5
    assert torch.allclose(model.log_vars.grad, expected, atol=1e-6)
    assert (model.log_vars.grad.abs() > 0).all()


def test_uncertainty_gradients_reach_trunk_and_both_heads():
    model = MTPLM(tiny_gpt2(), loss_weighting="uncertainty")
    ids, mask = batch()
    model(input_ids=ids, attention_mask=mask)["loss"].backward()
    g = _grads(model)
    assert g["lm.transformer.wte.weight"] and g["lm.transformer.h.0.attn.c_attn.weight"]
    assert g["extra_heads.0.fc_out.weight"] and g["log_vars"]


def test_weights_move_to_one_over_two_ce():
    """With CE fixed, minimising exp(-s) CE + s/2 gives exp(-s) = 1 / (2 CE)."""
    s = torch.nn.Parameter(torch.full((2,), math.log(2.0)))
    ce = torch.tensor([3.8, 5.7])
    opt = torch.optim.Adam([s], lr=0.05)
    for _ in range(3000):
        opt.zero_grad()
        ((torch.exp(-s) * ce).sum() + 0.5 * s.sum()).backward()
        opt.step()
    assert torch.allclose(torch.exp(-s.detach()), 1 / (2 * ce), rtol=1e-3)


def test_normalised_weighting_splits_gradients():
    """A2: model sees w/sum(w); s_i gets the same gradient as in 'uncertainty'."""
    ids, mask = batch()
    log_vars = torch.tensor([0.3, 1.1])
    w = torch.exp(-log_vars)
    w_norm = (w / w.sum()).tolist()

    norm = MTPLM(tiny_gpt2(seed=9), loss_weighting="uncertainty_norm")
    unc = MTPLM(tiny_gpt2(seed=9), loss_weighting="uncertainty")
    fix = MTPLM(tiny_gpt2(seed=9), loss_weights=w_norm, loss_weighting="fixed")
    for m in (unc, fix):
        m.extra_heads.load_state_dict(norm.extra_heads.state_dict())
    with torch.no_grad():
        norm.log_vars.copy_(log_vars)
        unc.log_vars.copy_(log_vars)
    assert torch.allclose(norm.head_weights(), torch.tensor(w_norm))
    assert math.isclose(norm.head_weights().sum().item(), 1.0, rel_tol=1e-6)

    for m in (norm, unc, fix):
        m(input_ids=ids, attention_mask=mask)["loss"].backward()
    gf = dict(fix.named_parameters())
    for n, p in norm.named_parameters():
        if n != "log_vars" and p.grad is not None:
            assert torch.allclose(p.grad, gf[n].grad, atol=1e-6), n
    assert torch.allclose(norm.log_vars.grad, unc.log_vars.grad, atol=1e-6)


def test_optimizer_groups_and_schedule_for_loss_weights():
    from train import make_optimizer, make_scheduler

    model = MTPLM(tiny_gpt2(), loss_weighting="uncertainty")
    opt = make_optimizer(model, _cfg())
    lw_groups = [g for g in opt.param_groups if g.get("is_loss_weight")]
    assert len(lw_groups) == 1 and lw_groups[0]["params"][0] is model.log_vars
    assert lw_groups[0]["lr"] == 1e-2 and lw_groups[0]["weight_decay"] == 0.0
    others = [p for g in opt.param_groups if not g.get("is_loss_weight") for p in g["params"]]
    assert all(p is not model.log_vars for p in others)
    assert len(others) == sum(1 for _ in model.parameters()) - 1

    sched = make_scheduler(opt, _cfg(), warmup_steps=10, total_steps=100)
    model_lrs, lw_lrs = [], []
    for _ in range(100):
        model_lrs.append(opt.param_groups[0]["lr"])
        lw_lrs.append(lw_groups[0]["lr"])
        opt.step()
        sched.step()
    assert model_lrs[0] == 0.0 and math.isclose(max(model_lrs), 5e-5)  # warm-up then decay
    assert all(math.isclose(x, 1e-2) for x in lw_lrs)                   # constant


def test_base_and_standard_mtp_optimizer_unchanged():
    """Phase 1 models still get exactly the two Phase 1 parameter groups."""
    from train import make_optimizer

    for model in (BaseLM(tiny_gpt2()), MTPLM(tiny_gpt2())):
        opt = make_optimizer(model, _cfg())
        assert len(opt.param_groups) == 2
        assert sum(len(g["params"]) for g in opt.param_groups) == sum(1 for _ in model.parameters())


def test_head2_accept_rate_matches_manual_count():
    model = MTPLM(tiny_gpt2(seed=11))
    torch.nn.init.normal_(model.extra_heads[0].fc_out.weight, std=0.5)   # make head 2 differ
    ids, mask = batch()
    res = evaluate(model, [{"input_ids": ids, "attention_mask": mask}], torch.device("cpu"))
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask)
    draft = out["head2_logits"].argmax(-1)
    verify = out["logits"].argmax(-1)
    hits = sum(int(draft[b, t] == verify[b, t + 1]) for b in range(B) for t in range(T - 2))
    assert math.isclose(res["head2_accept_rate"], hits / (B * (T - 2)), rel_tol=1e-9)
    assert 0.0 <= res["head2_accept_rate"] <= 1.0
