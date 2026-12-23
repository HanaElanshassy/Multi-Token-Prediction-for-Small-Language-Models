Target `gpt2-large` (774M), draft `distilbert/distilgpt2` (82M), NVIDIA A100-SXM4-40GB, torch.float16, greedy, batch 1, 50 WikiText-2 test prompts of 64 tokens, 128 new tokens each.
Speedup = total baseline time / total method time. Identical = outputs equal to the baseline, token for token.

| Method | Latency per prompt (s) | ms / token | Tokens/s | Speedup | Speedup range (per prompt) | Peak mem (MB) | Acceptance rate | Tokens per target call | Identical |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 3.260 ± 0.040 | 25.47 | 39.3 | 1.00x | 1.00–1.00x | 1677 | - | 1.00 | 50/50 |
| hf_generate | 3.331 ± 0.034 | 26.02 | 38.4 | 0.98x | 0.95–1.00x | 1677 | - | - | 50/50 |
| spec_g1 | 2.616 ± 0.133 | 20.44 | 48.9 | 1.25x | 1.09–1.35x | 1680 | 81.1% | 1.78 | 47/50 |
| spec_g2 | 2.187 ± 0.200 | 17.08 | 58.5 | 1.49x | 1.13–1.78x | 1680 | 73.6% | 2.41 | 47/50 |
| spec_g3 | 2.040 ± 0.274 | 15.94 | 62.7 | 1.60x | 1.11–2.12x | 1680 | 65.8% | 2.88 | 47/50 |
| spec_g4 | 1.990 ± 0.339 | 15.54 | 64.3 | 1.64x | 1.05–2.35x | 1681 | 59.1% | 3.25 | 47/50 |
| spec_g5 | 2.001 ± 0.404 | 15.64 | 64.0 | 1.63x | 0.98–2.64x | 1681 | 53.4% | 3.53 | 47/50 |
| spec_g6 | 2.034 ± 0.464 | 15.89 | 62.9 | 1.60x | 0.92–2.80x | 1681 | 48.7% | 3.76 | 47/50 |
| spec_g8 | 2.156 ± 0.600 | 16.85 | 59.4 | 1.51x | 0.81–3.03x | 1681 | 41.1% | 4.09 | 47/50 |
