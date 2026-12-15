Evaluation uses head 1 (next-token) only, for both models.

| model | val_loss | val_ppl | val_top1 | test_loss | test_ppl | test_top1 | train_time_min | peak_mem_MB | params_M |
|---|---|---|---|---|---|---|---|---|---|
| distilgpt2 zero-shot (no fine-tuning) | 4.4809 | 88.32 | 26.17% | - | - | - | - | - | 81.91 |
| base | 3.6475 | 38.38 | 36.02% | 3.6382 | 38.02 | 36.22% | 6.36 | 2536.79 | 81.91 |
| mtp | 3.7537 | 42.68 | 34.94% | 3.7451 | 42.32 | 35.01% | 8.87 | 2867.18 | 83.10 |
