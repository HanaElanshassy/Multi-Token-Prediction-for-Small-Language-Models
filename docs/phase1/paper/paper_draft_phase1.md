# Multi-Token Prediction for Small Language Models: A Matched Comparison and a Learned Loss-Weighting Proposal

*Phase 1 draft, AIE417 Selected Topics in AI 1. Anonymous authors. To be converted to IEEE two-column format in Phase 2.*

---

## Abstract

Multi-token prediction (MTP) trains a language model to predict several future tokens from each position using additional output heads on a shared trunk. For large models it has been reported to improve results and allow faster decoding, but the gains were smaller or negative for the smallest models tested. We fine-tune DistilGPT2 (82M parameters) on WikiText-2 under a matched setup and compare a standard next-token prediction (NTP) baseline with a two-head MTP model trained with an equally weighted loss. Evaluated on next-token prediction with head 1 only, the MTP model reaches a test perplexity of 42.3 versus 38.0 for the baseline (top-1 accuracy 35.0% vs. 36.2%), while adding 1.4% parameters, 39% training time and 13% peak GPU memory. The second head reaches 16.1% top-1 accuracy on the t+2 target. With the fixed 0.5/0.5 loss, the next-token head gets half the weight it has in the baseline. For Phase 2 we propose to learn the head weights with uncertainty weighting instead, and we describe the evaluation and ablations we will use.

**Index Terms:** language modelling, multi-token prediction, multi-task learning, loss weighting, GPT-2.

---

## I. Introduction

Autoregressive language models are trained with next-token prediction: at each position t, the model maximises the likelihood of token t+1 given tokens 1…t. Multi-token prediction (MTP) extends this objective by attaching k output heads to a shared transformer trunk, where head i predicts token t+i [1]. The extra targets give more training signal per position, and the extra heads can be used to propose several tokens at once for faster decoding [1], [8], [9].

Gloeckle et al. [1] report that the benefit of MTP grows with model size, and that their smallest models did worse with MTP than with next-token training on their benchmarks. Our experiments must run on a free T4 GPU, so we use a small model and check what MTP does at this scale, keeping everything except the training objective the same.

In this Phase 1 draft we report:

1. A reproducible pipeline (fixed official splits with data fingerprints, fixed seed, saved configs) and a two-head MTP implementation for DistilGPT2 with unit tests for target shifting, masking, loss computation and gradient flow.
2. A matched comparison of NTP and MTP (k = 2) on WikiText-2, reporting loss, perplexity, top-1 accuracy, training time, peak memory and parameter count.
3. An improvement proposal (learned uncertainty-based loss weighting [2]) based on our results, with a plan for evaluating it in Phase 2.

## II. Related Work

**Multi-token prediction.** Predicting several future tokens has been explored for sequence-to-sequence pre-training, e.g. ProphetNet predicts future n-grams [10]. Gloeckle et al. [1] train decoder-only LLMs with k independent output heads on a shared trunk and report gains on code generation benchmarks and up to 3× faster inference with self-speculative decoding; the gains grow with model size. DeepSeek-V3 [3] uses sequential MTP modules and weights the MTP loss with a small factor (0.3, then 0.1 later in training).

**Parallel and speculative decoding.** Blockwise parallel decoding [8] uses extra heads to propose several tokens that are then verified by the base model. Medusa [9] adds multiple decoding heads to a frozen or fine-tuned LLM for the same purpose. Speculative decoding [11] uses a separate small draft model. We do not study decoding speed in Phase 1.

**Loss balancing in multi-task learning.** MTP is a multi-task problem: each offset is a task sharing one trunk. Kendall et al. [2] weight task losses by learned homoscedastic uncertainty, and Liebel and Körner [4] propose a variant of its regularisation term. GradNorm [5] balances tasks by normalising gradient sizes. Xin et al. [6] and Kurin et al. [7] find that well-tuned fixed weights often perform as well as such methods, so our ablations include fixed-weight baselines.

**Backbone and data.** We use DistilGPT2, a distilled version of GPT-2 [12] trained with the procedure of [13], and the WikiText-2 benchmark [14].

## III. Method

### A. Shared trunk and heads

Let `h_t ∈ R^768` be the final hidden state of the DistilGPT2 transformer at position t. Because attention is causal, `h_t` depends only on tokens 1…t.

* **Head 1 (offset +1)** is the pretrained language-modelling head: `logits¹_t = W_E h_t`, where `W_E` is the output projection tied to the input embeddings.
* **Head 2 (offset +2)** applies a small residual block before the *shared* projection:
  `h'_t = h_t + W_out · GELU(W_in · LN(h_t))`, `logits²_t = W_E h'_t`.
  `W_out` and its bias are zero-initialised, so at initialisation head 2 is an exact copy of head 1. We chose this instead of a random head, whose initial loss would be around ln 50,257 ≈ 10.8. Head 2 adds 2 × (768² + 768) + 2 × 768 ≈ 1.18M parameters.

The NTP baseline is the same model without head 2.

### B. Target shifting and masking

For a block of length T = 128, head k is trained on predictions at positions 0…T−k−1 against targets at positions k…T−1, i.e. `pred = logits^k[:, :T−k]`, `target = input_ids[:, k:]`. Head 1 is therefore trained on 127 positions per block and head 2 on 126. A (position, target) pair is valid only if both positions have `attention_mask = 1`; invalid targets are set to −100 and ignored by the cross-entropy. With our concatenate-and-chunk pipeline there is no padding, but the mask logic is kept and unit-tested for generality.

### C. Training objective

The per-head loss `CE_k` is the mean token-level cross-entropy over valid positions, computed in float32 even under FP16 autocast. The Standard MTP loss is

`L_MTP = 0.5 · CE₁ + 0.5 · CE₂`,

which keeps the loss on the same scale as the baseline loss `L_NTP = CE₁`, so the same learning rate can be used for both.

### D. Evaluation

Both models are evaluated with head 1 only, so they are compared on the same next-token task. Metrics are accumulated over the whole split and divided once: `loss = Σ NLL / N_valid`, `PPL = exp(loss)`, `top-1 = #correct / N_valid`. For the MTP model we also report head-2 top-1 accuracy on the t+2 target.

### E. Verification

31 pytest unit tests check: (i) head-k targets equal `input_ids[:, t+k]` and have length T−k; (ii) padded positions are excluded both as inputs and as targets; (iii) the loss equals a manual mean over valid tokens, the baseline CE₁ matches the Hugging Face loss, and the MTP loss equals the weighted sum; (iv) head 2 starts as an exact copy of head 1; (v) after one backward pass, gradients are non-zero in the backbone, head 1 and head 2, and CE₁ does not reach head 2's private parameters; (vi) one optimizer step reduces the loss; (vii) evaluation uses head 1 only and is token-weighted rather than batch-weighted; (viii) data blocks have a fixed length and the seeded shuffle is reproducible; (ix) head 2 at position t does not change when tokens after t change (causality); (x) a model with three heads computes the weighted loss correctly; (xi) a batch with only padding gives zero loss without NaN gradients; (xii) with weight 0 on CE₂, head 2's own parameters get no gradient; (xiii) the parameter overhead of head 2 equals the size of its residual block.

## IV. Experimental Setup

| Item | Value |
|---|---|
| Dataset | WikiText-2 raw v1 (`Salesforce/wikitext`), official train/validation/test splits |
| Tokenizer | GPT-2 BPE, vocabulary 50,257, `pad_token = eos_token` |
| Preprocessing | Concatenate all text, split into 128-token blocks, no padding |
| Split sizes (blocks / tokens) | train 18,686 / 2,391,808; val 1,931 / 247,168; test 2,213 / 283,264 |
| Data fingerprints (SHA-256, 16 hex) | train `4ecdb2b0be7a67f9`, val `aa959510eb6e50ba`, test `de96f07955f7299d` |
| Backbone | `distilbert/distilgpt2` (6 layers, d = 768, 81.9M parameters) |
| Optimiser | AdamW, lr 5e-5, β = (0.9, 0.999), ε = 1e-8, weight decay 0.01 (not on biases / LayerNorm) |
| Schedule | Linear warm-up for 5% of steps (58), then linear decay to 0 |
| Batch | 8 sequences × 4 accumulation steps = 32 sequences (4,096 tokens) per update |
| Budget | 2 epochs = 1,168 optimizer steps for both models |
| Other | Gradient clipping 1.0, FP16 mixed precision with GradScaler, seed 42 |
| Hardware / software | NVIDIA Tesla T4 (16 GB), Google Colab, PyTorch + Hugging Face Transformers |

The two configurations differ only in `model_type`, the number of heads and the loss weights. Training time excludes evaluation; peak memory is `torch.cuda.max_memory_allocated()` during training.

**Choice of model size and compute budget.** The project must run on a free 16 GB T4. DistilGPT2 (82M parameters) is pretrained, uses the GPT-2 tokenizer, and fine-tunes with batch 8 × 128 tokens using under 3 GB of GPU memory. Two epochs (1,168 optimizer steps, about 4.8M training tokens) took 6.4 minutes (Base) and 8.9 minutes (MTP), which leaves time for three models and three seeds in Phase 2. Both models start from the same pretrained checkpoint (`distilbert/distilgpt2` on the Hugging Face Hub); fine-tuned weights were not saved in Phase 1 (`save_model: false`); the runs can be repeated from the configs and seed. We ran the full pipeline three times on Colab; loss, perplexity and top-1 accuracy were identical in all runs, and only wall-clock time changed slightly.

**Metric definitions.** Loss is the mean head-1 negative log-likelihood over all valid next-token positions of a split (127 per block); perplexity is `exp(loss)`; top-1 accuracy is the fraction of those positions where the arg-max token is correct; training time is wall-clock time of the training loop excluding evaluation; peak GPU memory is `torch.cuda.max_memory_allocated()` during training.

## V. Preliminary Results

### A. Main comparison

**Table I.** Head-1 evaluation of NTP and MTP (seed 42). Zero-shot is reported on the validation split.

| Model | Val loss | Val PPL | Val top-1 | Test loss | Test PPL | Test top-1 | Head-2 test top-1 | Train time | Peak mem | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| DistilGPT2 zero-shot | 4.481 | 88.32 | 26.17% | – | – | – | – | – | – | 81.91M |
| Base NTP | **3.647** | **38.38** | **36.02%** | **3.638** | **38.02** | **36.22%** | – | 6.4 min | 2,537 MB | 81.91M |
| Standard MTP (k = 2) | 3.754 | 42.68 | 34.94% | 3.745 | 42.32 | 35.01% | 16.08% | 8.9 min | 2,867 MB | 83.10M |

Fine-tuning reduces validation perplexity from 88.3 to 38.4. The MTP model is worse than the baseline on the next-token task: +0.107 test loss, +4.3 PPL (+11.3%) and −1.2 pp top-1. It takes 39% more training time and 13% more peak memory, while adding only 1.4% parameters. The only difference between the runs is head 2, which computes a second set of full-vocabulary logits (8 × 128 × 50,257) and its backward pass.

**Table II.** Validation PPL after each epoch.

| Model | Epoch 1 | Epoch 2 |
|---|---|---|
| Base NTP | 38.99 | 38.38 |
| Standard MTP | 44.06 | 42.68 |

The gap is 5.1 PPL after epoch 1 and 4.3 after epoch 2. With one seed and two epochs we cannot say whether it would keep shrinking with longer training.

![](loss_curves.png)

**Fig. 1.** Left: training cross-entropy per optimizer step (CE₁ for both models, CE₂ for the MTP head 2). Right: head-1 validation perplexity after each epoch.

### B. Training dynamics

At the end of training, the MTP model's running CE₁ is ≈3.78, versus ≈3.63 for the baseline, while CE₂ is ≈5.67. CE₂ drops from 8.36 (step 20) to 6.12 (step 200), then decreases slowly. After warm-up, the global gradient norm is ≈1.1–1.2 for MTP versus ≈2.0–2.3 for the baseline.

### C. Discussion

This is in line with [1], where MTP did not help the smallest models. Our Phase 1 results do not show the cause of the gap. One factor we can change directly is the loss weighting: with 0.5/0.5, head 1 gets half the weight it has in the baseline, and the harder t+2 loss gets the same weight. Other possible factors, such as the two heads competing for the capacity of the shared trunk, were not measured. Phase 2 tests the weighting factor.

**Limitations.** All numbers come from a single seed; the differences must be confirmed with additional seeds. We fine-tune a pretrained model for 2 epochs on a small dataset, which differs from the pre-training setting of [1]. We do not yet evaluate MTP for decoding speed.

## VI. Proposed Improvement (Phase 2)

We propose to learn the head weights with homoscedastic uncertainty weighting [2]. Each head i has a learnable scalar `s_i = log σ_i²`, and the loss becomes

`L = Σ_i exp(−s_i) · CE_i + ½ s_i`.

For fixed `CE_i`, the minimum is at `exp(s_i) = 2 CE_i`, so the weight moves toward `1/(2 CE_i)` and the head with the higher loss gets a lower weight. If the losses stay near our Phase 1 values, this gives about 60/40 in favour of head 1 instead of 50/50. We initialise `s_i = ln 2`, so the improved model starts identical to Standard MTP, and train the two scalars with their own learning rate (1e-2, no weight decay), since at the model learning rate they would move by at most ≈0.06 in 1,168 steps. The method adds two parameters.

**Evaluation plan.** Base NTP, Standard MTP and Improved MTP will be compared with identical splits, tokenizer, initial checkpoint, evaluation code and step budget, over seeds 42/43/44 (mean ± std). Besides loss, PPL, top-1, time and memory, we will report the PPL gap recovery `R = (PPL_MTP − PPL_imp)/(PPL_MTP − PPL_base)`, the learned weight trajectories, and head-2 top-1. Ablations: (A1) fixed weights set to the learned final values, to test whether adaptivity matters; (A2) normalised learned weights (sum to 1), to separate the effect of the head ratio from the change in overall loss scale; and, if time allows, (A3) hand-tuned 0.8/0.2 weights and (A4) a lower learning rate for `s`. The full proposal is in a separate document.

## VII. Conclusion

Under a matched protocol on a T4, two-head MTP fine-tuning of DistilGPT2 on WikiText-2 increases next-token test perplexity from 38.0 to 42.3 at a 39% training-time cost, while producing a t+2 head with 16.1% top-1 accuracy. In Phase 2 we will test whether learning the loss weights reduces this gap.

## Reproducibility

Code, configs, unit tests, training logs and metrics are available at https://github.com/ganna-mohamed20/Multi-Token-Prediction-for-Small-Language-Models. All runs use seed 42 and the split fingerprints listed in Section IV. The function `group_texts` follows the Hugging Face `run_clm.py` example; the model, tokenizer and dataset are loaded with the Hugging Face libraries. We used an AI assistant for help with parts of the code and writing.

## References

[1] F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz, G. Synnaeve, "Better & faster large language models via multi-token prediction," in *Proc. ICML*, 2024.
[2] A. Kendall, Y. Gal, R. Cipolla, "Multi-task learning using uncertainty to weigh losses for scene geometry and semantics," in *Proc. CVPR*, 2018.
[3] DeepSeek-AI, "DeepSeek-V3 technical report," arXiv:2412.19437, 2024.
[4] L. Liebel, M. Körner, "Auxiliary tasks in multi-task learning," arXiv:1805.06334, 2018.
[5] Z. Chen, V. Badrinarayanan, C.-Y. Lee, A. Rabinovich, "GradNorm: Gradient normalization for adaptive loss balancing in deep multitask networks," in *Proc. ICML*, 2018.
[6] D. Xin, B. Ghorbani, A. Garg, O. Firat, J. Gilmer, "Do current multi-task optimization methods in deep learning even help?," in *Proc. NeurIPS*, 2022.
[7] V. Kurin, A. De Palma, I. Kostrikov, S. Whiteson, M. P. Kumar, "In defense of the unitary scalarization for deep multi-task learning," in *Proc. NeurIPS*, 2022.
[8] M. Stern, N. Shazeer, J. Uszkoreit, "Blockwise parallel decoding for deep autoregressive models," in *Proc. NeurIPS*, 2018.
[9] T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, T. Dao, "Medusa: Simple LLM inference acceleration framework with multiple decoding heads," in *Proc. ICML*, 2024.
[10] W. Qi, Y. Yan, Y. Gong, D. Liu, N. Duan, J. Chen, R. Zhang, M. Zhou, "ProphetNet: Predicting future n-gram for sequence-to-sequence pre-training," in *Findings of EMNLP*, 2020.
[11] Y. Leviathan, M. Kalman, Y. Matias, "Fast inference from transformers via speculative decoding," in *Proc. ICML*, 2023.
[12] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever, "Language models are unsupervised multitask learners," OpenAI Tech. Rep., 2019.
[13] V. Sanh, L. Debut, J. Chaumond, T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.
[14] S. Merity, C. Xiong, J. Bradbury, R. Socher, "Pointer sentinel mixture models," in *Proc. ICLR*, 2017.
