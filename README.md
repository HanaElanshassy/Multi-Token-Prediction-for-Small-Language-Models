# AIE417: Multi-Token Prediction (MTP) for a Small Language Model

We fine-tune `distilbert/distilgpt2` (82M parameters) on WikiText-2 and compare three
models under the same training setup, small enough for a free Colab / Kaggle T4:

1. **Base NTP**: plain next-token prediction.
2. **Standard MTP**: 2 heads (t+1, t+2), fixed loss weights 0.5 / 0.5.
3. **Improved MTP**: the same 2-head model, but the loss weight of each head is
   learned with uncertainty weighting (Kendall et al., 2018).

Bonus: speculative decoding with a separate draft model, an inference speed-up that
does not use MTP heads (see [`bonus/`](bonus/)).

## Repository structure

```
├── data.py            load -> tokenize -> concatenate -> 128-token blocks -> DataLoaders
├── models.py          BaseLM, MTPLM (fixed / learned loss weights), shifting + masking helpers
├── train.py           training loop (AMP, grad accumulation, scheduler, logging, timing, memory)
├── evaluate.py        head-1 loss / perplexity / top-1, head-2 accuracy and acceptance rate
├── compare.py         Phase 1 table and loss curves (base vs MTP)
├── summarize.py       Phase 2 table over seeds (mean ± std, gap recovery) and figures
├── demo.py            live demo: the three models complete the same prompt
├── utils.py           seeding, config loading, JSON helpers
├── configs/
│   ├── base.yaml            Base NTP
│   ├── mtp.yaml             Standard MTP (also used for ablations A1 / A3 with --loss_weights)
│   ├── improved.yaml        Improved MTP (learned loss weights)
│   └── ablation_norm.yaml   ablation A2 (learned weights normalised to sum to 1)
├── bonus/
│   ├── speculative.py       greedy speculative decoding with a draft model
│   └── benchmark.py         baseline vs speculative: latency, tokens/s, speedup, memory
├── notebooks/
│   ├── phase1_colab.ipynb   Phase 1: base vs MTP
│   ├── phase2_colab.ipynb   Phase 2: 3 models x 3 seeds + ablations, summary, demo
│   └── bonus_colab.ipynb    bonus benchmark and demo
├── tests/
│   ├── test_mtp.py          shifting, masking, loss, gradients, learned weights, evaluation, data
│   └── test_speculative.py  speculative decoding gives the same output as greedy decoding
├── results/
│   ├── phase1/              base + mtp runs (seed 42), comparison table, loss curves
│   ├── phase2/              one folder per run: <variant>_s<seed>/ + summary + figures
│   └── bonus/               benchmark output per target model
└── docs/
    └── phase1/              Phase 1 paper draft and improvement proposal
```

Every run folder holds `config.yaml` (exact config used), `data_stats.json` (split sizes
and fingerprints), `train_log.jsonl` (every 20 optimizer steps) and `metrics.json`
(final val/test metrics, training time, peak GPU memory, parameter count).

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
| Budget | 2 epochs = 1,168 optimizer steps for every model |
| Precision / hardware | FP16 mixed precision, NVIDIA T4 16 GB |
| Seeds | Phase 1: 42. Phase 2: 42, 43, 44 (mean ± sample std reported) |
| Standard MTP | k = 2 heads, loss = 0.5·CE₁ + 0.5·CE₂ |
| Improved MTP | k = 2 heads, loss = Σ exp(−sᵢ)·CEᵢ + ½·Σ sᵢ, sᵢ learned (init ln 2, lr 1e-2) |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q          # all unit tests, CPU, a few seconds
```

The easiest way is to open a notebook in Colab or Kaggle with a T4 GPU and run all cells:
`notebooks/phase2_colab.ipynb` (main results; on Kaggle pick GPU T4 x2 and it runs two trainings at once) and `notebooks/bonus_colab.ipynb` (bonus).

From the command line:

```bash
# Phase 1
python train.py --config configs/base.yaml
python train.py --config configs/mtp.yaml
python compare.py

# Phase 2 (one seed shown; the notebook loops over 42, 43, 44)
python train.py --config configs/base.yaml     --seed 43 --run_name base     --output_dir results/phase2/base_s43
python train.py --config configs/mtp.yaml      --seed 43 --run_name mtp      --output_dir results/phase2/mtp_s43
python train.py --config configs/improved.yaml --seed 43 --run_name improved --output_dir results/phase2/improved_s43
# A1: fixed weights = final learned weights of improved_s43 (metrics.json -> final_raw_weights)
python train.py --config configs/mtp.yaml --seed 43 --run_name a1_fixed_learned \
    --loss_weights <w1> <w2> --output_dir results/phase2/a1_fixed_learned_s43
# A2: learned weights normalised to sum to 1
python train.py --config configs/ablation_norm.yaml --seed 43 --run_name ablation_norm \
    --output_dir results/phase2/ablation_norm_s43
python summarize.py --root results/phase2
python demo.py --root results/phase2 --seed 42      # needs runs saved with --save_model

# Bonus
python -m bonus.benchmark --target gpt2-large --draft distilbert/distilgpt2 --out results/bonus/gpt2-large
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
* **Loss**: each CE is a mean over its valid positions, computed in float32.
* **Evaluation**: head 1 only, so all models are scored on the same task.

```python
out = model(input_ids=input_ids, attention_mask=attention_mask)   # [B, T] each
# base: {"loss", "logits" [B,T,V], "ce1"}
# mtp:  {"loss", "logits" [B,T,V] (head 1), "head2_logits" [B,T,V], "ce1", "ce2"}
```

## Phase 2: Improved MTP (learned loss weights)

Only one component changes: how CE₁ and CE₂ are combined into the training loss.
Backbone, heads, data, budget and evaluation stay the same.

* Each head gets one learnable scalar `s_i = log σ_i²`; the loss is
  `L = Σ exp(−s_i)·CE_i + ½·Σ s_i` (Kendall et al., 2018). `exp(−s_i)` is the head
  weight, the `½·s_i` term stops all weights from going to 0. With CE_i fixed the
  optimum is `exp(−s_i) = 1 / (2·CE_i)`, so the head with the higher loss gets the lower weight.
* `s_i` starts at `ln 2` (weight 0.5), so at step 0 the model is exactly Standard MTP (tested).
* `s_i` are float32, in their own AdamW group: lr 1e-2, no weight decay, constant lr
  (the model weights keep the linear warm-up/decay). They are not included in
  gradient clipping, so the trunk is clipped exactly as in Standard MTP.
* 2 extra parameters, no extra compute worth measuring.

Ablations:

| ID | Variant | Question |
|---|---|---|
| A1 | Fixed weights set to the final learned values (per seed) | Does it matter that the weights change during training, or only where they end up? |
| A2 | Learned weights normalised to sum to 1 | Is the effect from the ratio between heads, or from the smaller overall loss scale (which acts like a lower learning rate for the trunk)? |
| A3 | Fixed hand-picked 0.8 / 0.2 | Does learning beat a simple manual choice? |
| A4 (optional) | lr 1e-3 for `s_i` | Sensitivity to the learning rate of `s_i` |

A2 is implemented with `detach()`: the `s_i` get the same gradient as in Improved MTP,
but the trunk and heads only see `w_i / Σ w_j` (see `MTPLM.combine_losses`).

## Metrics

* `loss = Σ NLL / N_valid_tokens` over the whole split (head 1), `perplexity = exp(loss)`
* `top1_acc = #correct next-token argmax / N_valid_tokens`
* `train_time_s`: wall-clock of training only (evaluation excluded)
* `peak_gpu_mem_allocated_MB`: `torch.cuda.max_memory_allocated()` during training
* Target metric for Phase 2 (fixed before running): head-1 test perplexity
* Gap recovery `R = (PPL_mtp − PPL_x) / (PPL_mtp − PPL_base)`, per seed then averaged
* `head2_top1_acc`: head-2 accuracy on token t+2
* `head2_accept_rate`: how often the head-2 guess for t+2 equals the head-1 prediction at
  t+1, i.e. what a greedy self-speculative decoder would accept (teacher-forced, so an approximation)

## Results

### Phase 1 (seed 42, Tesla T4)

Evaluation uses head 1 (next token) only. Full files in [`results/phase1/`](results/phase1/).

| Model | Val PPL | Test loss | Test PPL | Test top-1 | Head-2 test top-1 | Train time | Peak GPU mem | Params |
|---|---|---|---|---|---|---|---|---|
| distilgpt2 zero-shot | 88.32 | – | – | – | – | – | – | 81.91M |
| Base NTP | 38.38 | 3.638 | 38.02 | 36.22% | – | 6.4 min | 2,537 MB | 81.91M |
| Standard MTP (k = 2) | 42.68 | 3.745 | 42.32 | 35.01% | 16.08% | 8.9 min | 2,867 MB | 83.10M |

![loss curves](results/phase1/loss_curves.png)

MTP is worse than the baseline on next-token prediction (+4.3 test PPL), takes
39% more training time and 13% more memory, and has 1.4% more parameters.

### Phase 2

Will be added from `results/phase2/summary.md` after the runs.

## Documents

* Phase 1 paper draft: [`docs/phase1/paper/paper_draft_phase1.pdf`](docs/phase1/paper/paper_draft_phase1.pdf) (Markdown source next to it)
* Improvement proposal: [`docs/phase1/proposal/improvement_proposal.pdf`](docs/phase1/proposal/improvement_proposal.pdf)

## Code sources

The pretrained models and tokenizer come from Hugging Face (`distilbert/distilgpt2`,
`gpt2`, `gpt2-medium`, `gpt2-large`) and the dataset is `Salesforce/wikitext`.
We used an AI assistant for help with parts of the code and writing.

| Part | Status |
|---|---|
| `models.py`, `train.py`, `evaluate.py`, `compare.py`, `summarize.py`, `demo.py`, `utils.py`, `bonus/`, `tests/` | Written for this project |
| Uncertainty loss weighting in `MTPLM.combine_losses` | Our implementation of the formula in Kendall et al. (2018) |
| Speculative decoding in `bonus/speculative.py` | Our implementation of the greedy case of Leviathan et al. (2023) |
| `group_texts` in `data.py` | Adapted from the Hugging Face `run_clm.py` example (concatenate + chunk) |
| Pretrained weights, tokenizer, dataset, `get_scheduler`, AdamW, KV cache class | Reused from Hugging Face `transformers` / `datasets` and PyTorch |

## Phase 2 Findings & Updates

We have updated the repository with the results from Phase 2, comparing Base NTP, Standard MTP, and Improved MTP, alongside ablations. The result logs and trained weights (for seed 42) can be found in the associated run folders or the `phase2_results.zip` archive.

### Phase 2 Summary
All numbers: mean ± sample std over seeds. Loss / PPL / top-1 use head 1 only.
Top-1 and acceptance rate in %. w1, w2 = final weight of CE1, CE2 seen by the model.

| Model | Seeds | Val loss | Val PPL | Test loss | Test PPL | Test top-1 | Head-2 top-1 | Head-2 accept | Train time (min) | Peak mem (MB) | Params (M) | w1 | w2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base NTP | 42,43,44 | 3.6472 ± 0.0005 | 38.37 ± 0.02 | 3.6379 ± 0.0011 | 38.01 ± 0.04 | 36.21 ± 0.02 | - | - | 1.81 ± 0.07 | 2540 ± 1 | 81.91 ± 0.00 | - | - |
| Standard MTP | 42,43,44 | 3.7546 ± 0.0005 | 42.72 ± 0.02 | 3.7450 ± 0.0007 | 42.31 ± 0.03 | 35.03 ± 0.03 | 16.09 ± 0.04 | 30.48 ± 0.08 | 2.16 ± 0.01 | 2869 ± 2 | 83.10 ± 0.00 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| Improved MTP | 42,43,44 | 3.7359 ± 0.0004 | 41.93 ± 0.02 | 3.7242 ± 0.0003 | 41.44 ± 0.01 | 35.18 ± 0.03 | 15.05 ± 0.03 | 28.15 ± 0.06 | 2.15 ± 0.04 | 2869 ± 2 | 83.10 ± 0.00 | 0.132 ± 0.000 | 0.086 ± 0.000 |
| A1: fixed at learned values | 42,43,44 | 3.7174 ± 0.0004 | 41.16 ± 0.02 | 3.7059 ± 0.0002 | 40.69 ± 0.01 | 35.40 ± 0.02 | 15.25 ± 0.02 | 28.39 ± 0.06 | 2.12 ± 0.00 | 2867 ± 0 | 83.10 ± 0.00 | 0.132 ± 0.000 | 0.086 ± 0.000 |
| A2: normalised learned weights | 42,43,44 | 3.7181 ± 0.0003 | 41.18 ± 0.01 | 3.7079 ± 0.0008 | 40.77 ± 0.03 | 35.44 ± 0.04 | 15.69 ± 0.02 | 29.25 ± 0.07 | 2.14 ± 0.02 | 2869 ± 2 | 83.10 ± 0.00 | 0.604 ± 0.000 | 0.396 ± 0.000 |
| A3: fixed 0.8/0.2 | 42,43,44 | 3.6561 ± 0.0002 | 38.71 ± 0.01 | 3.6452 ± 0.0009 | 38.29 ± 0.03 | 36.08 ± 0.01 | 14.48 ± 0.03 | 26.02 ± 0.11 | 2.13 ± 0.01 | 2869 ± 2 | 83.10 ± 0.00 | 0.800 ± 0.000 | 0.200 ± 0.000 |

Gap recovery R = (PPL_mtp - PPL_x) / (PPL_mtp - PPL_base), test PPL, per seed then averaged. R = 0: same as Standard MTP, R = 1: same as Base NTP.
Paired difference = test PPL of the variant minus Standard MTP with the same seed (negative = better).

| Model | R | Paired ΔPPL vs Standard MTP | Per-seed ΔPPL |
|---|---|---|---|
| Improved MTP | 0.20 ± 0.01 | -0.87 ± 0.02 | -0.87, -0.90, -0.85 |
| A1: fixed at learned values | 0.38 ± 0.01 | -1.62 ± 0.02 | -1.61, -1.65, -1.61 |
| A2: normalised learned weights | 0.36 ± 0.00 | -1.54 ± 0.01 | -1.53, -1.54, -1.55 |
| A3: fixed 0.8/0.2 | 0.93 ± 0.00 | -4.02 ± 0.02 | -4.00, -4.02, -4.03 |


## Phase Two (Bonus): Speculative Decoding

In this phase, we implemented Speculative Decoding to accelerate Large Language Model inference while mathematically guaranteeing the exact same output as standard greedy decoding.

### Setup
*   **Target Model:** `gpt2-large` (774M parameters)
*   **Draft Model:** `distilbert/distilgpt2` (82M parameters)
*   **Generation:** 128 new tokens per prompt (WikiText-2 test set)

### Key Findings
*   **Speedup:** Achieved a peak speedup of **1.64x** over the baseline using a draft length (`gamma`) of 4.
*   **Throughput:** Increased from 39.3 tokens/s (baseline) to 64.3 tokens/s.
*   **Correctness:** Outputs were **100% identical** to the baseline for all 50 test prompts.
*   **Efficiency:** At `gamma=4`, the target model accepted ~59.1% of the draft model's predictions, generating an average of 3.25 tokens per target forward pass.

### Updated Files
*   `bonus/speculative.py`: Contains the core `speculative_generate` implementation ensuring fast verification of draft tokens.
*   `bonus/benchmark.py`: Benchmarking script updated with a patched GPU memory measurement to correctly isolate the baseline model's footprint.
*   `results/bonus/`: Directory containing comprehensive benchmark logs and plotted speedup graphs.
