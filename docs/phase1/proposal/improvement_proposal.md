# Improvement Proposal: Learned Loss Weights for the MTP Heads

AIE417 Selected Topics in AI 1, Phase 1

Improved model for Phase 2: Standard MTP (k = 2) with per-head loss weights learned by uncertainty weighting (Kendall et al., 2018) instead of the fixed 0.5/0.5 weights.

## 1. Problem

In Phase 1 we compared a next-token baseline (Base NTP) with a 2-head MTP model under the same setup (same data, seed 42, optimizer, schedule, 1,168 optimizer steps, FP16, T4). Both models were evaluated with head 1 only.

| Model | Test loss | Test PPL | Test top-1 | Train time | Peak GPU mem | Params |
|---|---|---|---|---|---|---|
| distilgpt2 zero-shot (val) | 4.481 | 88.32 | 26.17% | – | – | 81.91M |
| Base NTP | 3.638 | 38.02 | 36.22% | 6.4 min | 2,537 MB | 81.91M |
| Standard MTP (0.5/0.5) | 3.745 | 42.32 | 35.01% | 8.9 min | 2,867 MB | 83.10M |

Head 2 of the MTP model reached 16.08% top-1 accuracy on the test set (target t+2).

The MTP model is worse on next-token prediction by 4.3 test PPL and 1.2 points of top-1 accuracy. It has only 1.18M more parameters (+1.4%), so the gap is not caused by model size.

What we observed in the training logs:

- With `L = 0.5·CE₁ + 0.5·CE₂`, the next-token loss (the one we evaluate) has half the weight it has in the baseline.
- The two losses are on different levels: at the end of training CE₁ ≈ 3.79 and CE₂ ≈ 5.67. The fixed weights give both the same importance anyway.
- At the end of training, the running CE₁ of the MTP model is ≈ 3.79 while the baseline's is ≈ 3.63.
- The 0.5/0.5 values were chosen by hand. We did not tune them, and tuning by grid search would need several full runs.

We do not know yet how much of the gap is caused by the weighting. That is what the Phase 2 experiment is meant to find out.

## 2. Method

We use homoscedastic uncertainty weighting from Kendall et al. (2018). Each head i gets one learnable scalar `s_i = log σ_i²`. The loss becomes:

```
L = exp(-s₁)·CE₁ + exp(-s₂)·CE₂ + ½·(s₁ + s₂)
```

- `exp(-s_i)` is the weight of head i.
- The `½·s_i` term stops the model from pushing all weights to zero.
- If CE_i is held fixed, the loss is minimised at `exp(s_i) = 2·CE_i`, so the weight moves toward `1 / (2·CE_i)`. A head with a higher loss gets a lower weight.

If the losses stay close to the Phase 1 values (CE₁ ≈ 3.79, CE₂ ≈ 5.67), the weights would settle near 0.13 and 0.09, which is about 60% / 40% in favour of head 1. This is a calculation, not a measured result.

| | Standard MTP | Improved MTP |
|---|---|---|
| Backbone, data, tokenizer, splits, seed | distilgpt2, WikiText-2, block 128 | same |
| Head architecture | head 1 = lm_head, head 2 = zero-init residual MLP + shared lm_head | same |
| Optimizer and budget | AdamW 5e-5, linear warm-up/decay, 1,168 steps, batch 8×4 | same for all model weights |
| Loss | `0.5·CE₁ + 0.5·CE₂` | `Σ exp(-s_i)·CE_i + ½·s_i` |
| New parameters | – | 2 scalars |
| Evaluation | head 1 only | same |

Implementation plan:

- Initialise `s_i = ln 2`, so `exp(-s_i) = 0.5`. At step 0 the model is identical to Standard MTP.
- Give `s` its own parameter group with learning rate 1e-2, no weight decay and no decay schedule. With the model's learning rate (5e-5), Adam would move each `s_i` by at most about 1,168 × 5e-5 ≈ 0.06 over the whole run, so the weights would hardly change.
- Keep `s` in float32.
- Log `s₁`, `s₂` and `exp(-s_i)` every 20 steps.
- New tests: with `s = ln 2` the loss equals `0.5·CE₁ + 0.5·CE₂`; `s` receives a non-zero gradient; gradients still reach the backbone and both heads.

```python
# in MTPLM.__init__
self.log_vars = nn.Parameter(torch.full((num_heads,), math.log(2.0)))

# in MTPLM.forward
s = self.log_vars.float()
total = (torch.exp(-s) * torch.stack(ces)).sum() + 0.5 * s.sum()
```

## 3. Why this method

- It changes only the part we suspect: how the two losses are combined. Everything else stays the same.
- MTP is a multi-task setup (one task per offset, one shared trunk), and Kendall et al. designed this method for that case. In their experiments the learned weights gave better results than fixed weights.
- DeepSeek-V3 also gives its MTP loss a small weight (0.3, then 0.1 later in training), so a lower weight for the extra heads is used in practice. Here the weight is learned instead of fixed.
- It adds 2 parameters and almost no compute, so a change in results cannot be explained by a bigger model or more compute.
- Risk: when both weights drop to around 0.1, the overall loss scale drops too, which acts like a smaller learning rate for the trunk. Also, Xin et al. (2022) and Kurin et al. (2022) found that well-tuned fixed weights often do as well as adaptive methods. Ablations A1–A3 below check these points.

## 4. Evaluation plan for Phase 2

Target metric (fixed before running): head-1 test perplexity of Improved MTP compared with Standard MTP and Base NTP.

Setup: Base NTP, Standard MTP and Improved MTP with the same splits (fingerprints `4ecdb2b0be7a67f9`, `aa959510eb6e50ba`, `de96f07955f7299d`), tokenizer, starting checkpoint, evaluation code and budget (1,168 steps, effective batch 32). Seeds 42, 43 and 44, reported as mean ± std.

Metrics:

- Validation and test loss, perplexity and top-1 accuracy (head 1), training time, peak GPU memory, parameter count.
- Gap recovery `R = (PPL_MTP − PPL_improved) / (PPL_MTP − PPL_base)`. R = 0 means no change from Standard MTP; R = 1 means the same as Base NTP.
- The learned weights over training.
- Head-2 top-1 accuracy, to check that head 2 is still learning.

Ablations:

| ID | Variant | What it tests |
|---|---|---|
| A1 | Fixed weights set to the final learned values from the start | Does it matter that the weights change during training, or only their final values? |
| A2 | Learned weights normalised to sum to 1 | Is the effect from the ratio between heads or from the smaller overall loss scale? |
| A3 (if time) | Fixed weights 0.8 / 0.2 | Does the learned method beat a simple manual choice? |
| A4 (if time) | Learning rate 1e-3 for `s` | How sensitive is the method to its learning rate? |

Expected outcome: lower head-1 test PPL than Standard MTP, by more than the seed std, while head 2 keeps a similar top-1 accuracy, and training time and memory stay about the same. We will report the results even if this does not happen.

## References

1. F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz, G. Synnaeve, "Better & Faster Large Language Models via Multi-token Prediction," ICML, 2024. arXiv:2404.19737.
2. A. Kendall, Y. Gal, R. Cipolla, "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics," CVPR, 2018. arXiv:1705.07115.
3. DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437, 2024.
4. D. Xin, B. Ghorbani, A. Garg, O. Firat, J. Gilmer, "Do Current Multi-Task Optimization Methods in Deep Learning Even Help?," NeurIPS, 2022. arXiv:2209.11379.
5. V. Kurin, A. De Palma, I. Kostrikov, S. Whiteson, M. P. Kumar, "In Defense of the Unitary Scalarization for Deep Multi-Task Learning," NeurIPS, 2022. arXiv:2201.04122.
