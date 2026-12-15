# Bonus: speculative decoding with a draft model

An inference speed-up that is not multi-token prediction and does not use MTP heads.
The target model is a normal GPT-2 with its single LM head. A smaller model that uses
the same tokenizer (the draft) guesses the next `gamma` tokens, and the target checks
all of them in one forward pass (Leviathan et al., 2023; Chen et al., 2023).

## Method (greedy case)

Each step:

1. The draft proposes `gamma` tokens greedily, one forward pass per token (cheap).
2. The target runs once on the proposals and gives its own greedy choice after each one.
3. We keep the longest prefix of proposals that matches the target's choices, then add
   one token from the target (the correction, or a free extra token if all matched).

So one target forward pass gives between 1 and `gamma + 1` tokens. Every kept token is
the target's own arg-max for the same prefix, so the output is the same as running the
target alone. Both models keep a KV cache; after each step both caches are cut back to
the accepted tokens.

Why it can be faster: for batch size 1, a forward pass of the big model is limited by
reading its weights from memory, so checking 5 tokens costs about the same as
generating 1. The speed-up depends on how often the draft agrees with the target and on
how much cheaper the draft is.

## Setup

| Item | Value |
|---|---|
| Target | `gpt2-large` (774M); optional `gpt2-medium` (355M) |
| Draft | `distilbert/distilgpt2` (82M), same GPT-2 tokenizer |
| Prompts | first 64 tokens of 50 evenly spaced WikiText-2 **test** blocks (+3 warm-up prompts not counted) |
| Decoding | greedy, batch 1, 128 new tokens, FP16, KV cache |
| Baseline | the same target, greedy with KV cache, one token per forward pass (same code style); `model.generate` also timed for reference |
| Hardware | NVIDIA T4 16 GB |

Reported: latency per prompt, ms per token, tokens/s, speedup (total baseline time / total
method time, plus the per-prompt range), peak GPU memory, acceptance rate, tokens per target
forward pass, and how many outputs are identical to the baseline.

## Files

* `speculative.py`: `greedy_generate` (baseline) and `speculative_generate`
* `benchmark.py`: runs every method on every prompt, writes `results/bonus/<target>/`
* `../tests/test_speculative.py`: on tiny random models in float32, the output must equal
  greedy decoding for several `gamma` and prompt lengths, a perfect draft must be accepted
  every time, a draft that is always wrong must still give the right output, and
  `max_new_tokens` / EOS must be respected.
* `../notebooks/bonus_colab.ipynb`: tests, benchmark, figure and a live demo.

## Notes

* In FP16 on a GPU, scoring several positions in one pass can differ in the last bits from
  scoring them one at a time, so in a near-tie the arg-max can flip. The benchmark counts how
  many outputs are identical to the baseline instead of assuming it.
* Extra memory: the draft model's weights and its KV cache.

## Results

Will be added from `results/bonus/<target>/summary.md` after the run.
