# AIE417: Multi-Token Prediction (MTP) for a Small Language Model

Fine-tune `distilbert/distilgpt2` (82M params) on WikiText-2 and compare three
models under a matched training setup that fits a free Colab / Kaggle T4:

1. **Base NTP**: plain next-token prediction.
2. **Standard MTP**: 2 heads (t+1, t+2), fixed loss weights 0.5 / 0.5.
3. **Improved MTP**: the same 2-head model, but the loss weight of each head is
   learned with uncertainty weighting (Kendall et al., 2018).

## Documents

* Paper draft: [`docs/paper/paper_draft_phase1.pdf`](docs/paper/paper_draft_phase1.pdf) (Markdown source next to it)
* Improvement proposal: [`docs/proposal/improvement_proposal.pdf`](docs/proposal/improvement_proposal.pdf)

## Setup

| Item | Value |
|---|---|
| Dataset | `Salesforce/wikitext`, `wikitext-2-raw-v1` (official train / validation / test splits) |
| Tokenizer | GPT-2 BPE (`pad_token = eos_token`) |
| Backbone | `distilbert/distilgpt2` |
| Sequence length | 128 (concatenate + chunk, no padding) |
| Batch / grad accumulation | 8 × 4 = 32 sequences per optimizer step |
| Optimizer | AdamW, lr 5e-5, weight decay 0.01 (not on bias / LayerNorm), grad clip 1.0 |
| LR schedule | linear warm-up (5%) then linear decay to 0 |
| Epochs / seed / precision | 2 / 42 / FP16 mixed precision |
| Standard MTP | k = 2 heads, loss = 0.5·CE₁ + 0.5·CE₂ |
| Improved MTP | k = 2 heads, loss = Σ exp(−sᵢ)·CEᵢ + ½·Σ sᵢ, sᵢ learned (init ln 2, Adam lr 1e-2) |
| Phase 2 seeds | 42, 43, 44 (mean ± sample std reported) |

## Repository layout

```
configs/base.yaml, configs/mtp.yaml   identical except model_type / heads / output_dir
configs/improved.yaml       Standard MTP + learned loss weights (only the loss changes)
configs/ablation_norm.yaml  ablation A2: learned weights normalised to sum to 1
data.py        load -> tokenize -> concatenate -> 128-token blocks -> DataLoaders
models.py      BaseLM, MTPLM, shift_for_head, head_cross_entropy
train.py       training loop (AMP, grad accumulation, scheduler, logging, timing, memory)
evaluate.py    head-1 metrics: loss, perplexity, top-1 accuracy (token weighted)
compare.py     Phase 1: base vs MTP table (md/csv) + loss curves
summarize.py   Phase 2: all variants over seeds, mean ± std, gap recovery, figures
demo.py        live demo: the three models generate from the same prompt
tests/         pytest (31 tests): shifting, masking, loss, gradient flow, evaluation, data, causality, extra heads
notebooks/phase1_colab.ipynb   Phase 1 end-to-end run on Colab/Kaggle
notebooks/phase2_colab.ipynb   Phase 2: 3 models x 3 seeds + ablations, summary, demo
results/       Phase 1 runs (seed 42) + comparison + plot
results/phase2/<variant>_s<seed>/   Phase 2 runs (same files per run) + summary + figures
```

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q                              # 31 tests, CPU, a few seconds
python train.py --config configs/base.yaml       # base (+ zero-shot reference)
python train.py --config configs/mtp.yaml        # MTP, 2 heads
python compare.py --runs results/base results/mtp
```

Or open `notebooks/phase1_colab.ipynb` in Colab with a T4 runtime and run all cells.

## Model interface

```python
batch = {"input_ids": LongTensor[B, T], "attention_mask": LongTensor[B, T]}
out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
# base: {"loss", "logits" [B,T,V], "ce1"}
# mtp:  {"loss", "logits" [B,T,V] (head 1), "head2_logits" [B,T,V], "ce1", "ce2"}
```

## MTP design

* **Shared trunk**: the distilgpt2 transformer produces hidden states `h_t`.
* **Head 1** (offset +1): the original pretrained `lm_head` on `h_t`.
* **Head 2** (offset +2): a small residual block
  `h'_t = h_t + W_out·GELU(W_in·LN(h_t))` followed by the **shared** `lm_head`
  (tied to the input embeddings). `W_out` is zero-initialised, so head 2 starts
  as an exact copy of head 1 instead of from random weights. Extra parameters: ~1.2M.
* **Shifting**: head k uses `logits[:, :T-k]` against `input_ids[:, k:]`.
* **Masking**: a pair (t, t+k) counts only if both positions have
  `attention_mask == 1`; invalid targets are set to `-100` (ignored by CE).
* **Loss**: `L = 0.5·CE₁ + 0.5·CE₂`, each CE is a mean over its valid positions,
  computed in float32.
* **Evaluation**: head 1 only, so both models are scored on the same task.

## Metrics

* `loss = Σ NLL / N_valid_tokens` over the whole split, `perplexity = exp(loss)`
* `top1_acc = #correct next-token argmax / N_valid_tokens`
* `train_time_s`: wall-clock of training only (evaluation excluded)
* `peak_gpu_mem_allocated_MB`: `torch.cuda.max_memory_allocated()` during training

## Results (seed 42, Tesla T4)

Evaluation uses head 1 (next token) only, for both models. Full files in `results/`.

| Model | Val PPL | Test loss | Test PPL | Test top-1 | Head-2 test top-1 | Train time | Peak GPU mem | Params |
|---|---|---|---|---|---|---|---|---|
| distilgpt2 zero-shot | 88.32 | – | – | – | – | – | – | 81.91M |
| Base NTP | 38.38 | 3.638 | 38.02 | 36.22% | – | 6.4 min | 2,537 MB | 81.91M |
| Standard MTP (k = 2) | 42.68 | 3.745 | 42.32 | 35.01% | 16.08% | 8.9 min | 2,867 MB | 83.10M |

![loss curves](results/loss_curves.png)

MTP is worse than the baseline on next-token prediction (+4.3 test PPL), takes
39% more training time and 13% more memory, and has 1.4% more parameters.
These are single-seed results; Phase 2 adds seeds 43 and 44.

## Phase 2: Improved MTP (learned loss weights)

Only one component changes: how CE₁ and CE₂ are combined into the training loss.
Backbone, heads, data, budget and evaluation stay the same.

* Each head gets one learnable scalar `s_i = log σ_i²`; the loss is
  `L = Σ exp(−s_i)·CE_i + ½·Σ s_i` (Kendall et al., 2018). `exp(−s_i)` is the head
  weight, the `½·s_i` term stops all weights from going to 0. With CE_i fixed the
  optimum is `exp(−s_i) = 1 / (2·CE_i)`, so the head with the higher loss gets the lower weight.
* `s_i` starts at `ln 2` (weight 0.5), so at step 0 the model is exactly Standard MTP (tested).
* `s_i` are float32, in their own AdamW group: lr 1e-2, no weight decay, constant lr
  (the model weights keep the Phase 1 linear warm-up/decay). They are not included in
  gradient clipping, so the trunk is clipped exactly as in Standard MTP.
* 2 extra parameters, no extra compute worth measuring.
* Target metric (fixed before running): head-1 test perplexity. Also reported: gap recovery
  `R = (PPL_mtp − PPL_improved) / (PPL_mtp − PPL_base)`, head-2 top-1 accuracy, the learned
  weights, and the head-2 acceptance rate (how often the head-2 guess for t+2 equals the
  head-1 prediction at t+1, which is what a greedy self-speculative decoder would accept;
  measured teacher-forced, so it is an approximation).

Ablations:

| ID | Variant | Question |
|---|---|---|
| A1 | Fixed weights set to the final learned values (per seed) | Does it matter that the weights change during training, or only where they end up? |
| A2 | Learned weights normalised to sum to 1 | Is the effect from the ratio between heads, or from the smaller overall loss scale (which acts like a lower learning rate for the trunk)? |
| A3 (optional) | Fixed 0.8 / 0.2 | Does learning beat a simple manual choice? |
| A4 (optional) | lr 1e-3 for `s_i` | Sensitivity to the learning rate of `s_i` |

A2 is implemented with `detach()`: the `s_i` get the same gradient as in Improved MTP,
but the trunk and heads only see `w_i / Σ w_j` (see `MTPLM.combine_losses`).

Proposal: [`docs/proposal/improvement_proposal.md`](docs/proposal/improvement_proposal.md).

## Code sources

The pretrained model and tokenizer come from Hugging Face (`distilbert/distilgpt2`,
`gpt2`) and the dataset is `Salesforce/wikitext`. We used an AI assistant for help
with parts of the code and writing.

| Part | Status |
|---|---|
| `models.py`, `train.py`, `evaluate.py`, `compare.py`, `summarize.py`, `demo.py`, `utils.py`, `tests/` | Written for this project |
| Uncertainty loss weighting in `MTPLM.combine_losses` | Our implementation of the formula in Kendall et al. (2018) |
| `group_texts` in `data.py` | Adapted from the Hugging Face `run_clm.py` example (concatenate + chunk) |
| Pretrained weights, tokenizer, dataset, `get_scheduler`, AdamW | Reused from Hugging Face `transformers` / `datasets` and PyTorch |
