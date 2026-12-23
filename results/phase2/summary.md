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
