# FD1 bias: theory vs data

Closed form of the generator expansion checked symbolically: double_well: OK, vdp: OK, lorenz: OK

## double_well

Sample projection vs exact symbolic coefficients (max relative difference, orders 0-1): diff Σ11: 4.5e-13, drift b1: 6.2e-13

Non-true terms selected in ≥ 50% of FD1 fits at Δt = 0.006 by PASTIS or robust PASTIS:

| target | col | term | PASTIS freq | robust freq | mean coef (PASTIS) | full LS pooled ± SE | full LS, mean of 1-traj fits | predicted (1st order) | predicted (2nd) |
|---|---|---|---|---|---|---|---|---|---|
| diff | Σ11 | x1¹⁴ | 70% | 8% | +2.14e-06 | +5.05e-08 ± 6e-08 | +2.35e-06 | +0 | +0 |
| diff | Σ11 | x1¹³ | 69% | 2% | +3.22e-06 | +3.96e-07 ± 3e-07 | +3.78e-07 | +0 | +0 |
| diff | Σ11 | x1¹² | 66% | 2% | -7.1e-05 | -1.79e-06 ± 3e-06 | -6.89e-05 | +0 | +0 |
| diff | Σ11 | x1¹⁰ | 63% | 3% | +0.000885 | +2.5e-05 ± 4e-05 | +0.000769 | +0 | +0 |
| diff | Σ11 | x1¹¹ | 60% | 1% | -9.46e-05 | -1.54e-05 ± 1e-05 | -7.66e-06 | +0 | +0 |
| diff | Σ11 | x1⁶ | 58% | 9% | +0.0183 | +0.00275 ± 0.001 | +0.0127 | +0.0021 | +0.00227 |
| diff | Σ11 | x1⁸ | 57% | 3% | -0.00554 | -0.000193 ± 0.0003 | -0.0041 | +0 | -3.28e-05 |
| diff | Σ11 | x1⁹ | 54% | 0% | +0.000952 | +0.000202 ± 0.0001 | +3.98e-05 | +0 | +0 |

## vdp

Sample projection vs exact symbolic coefficients (max relative difference, orders 0-1): diff Σ11: 7.5e-14, diff Σ21: 1.4e-13, drift b1: 6.6e-14

Non-true terms selected in ≥ 50% of FD1 fits at Δt = 0.006 by PASTIS or robust PASTIS:

| target | col | term | PASTIS freq | robust freq | mean coef (PASTIS) | full LS pooled ± SE | full LS, mean of 1-traj fits | predicted (1st order) | predicted (2nd) |
|---|---|---|---|---|---|---|---|---|---|
| diff | Σ21 | x2² | 99% | 100% | +0.00283 | +0.00296 ± 3e-05 | +0.00339 | +0.00297 | +0.00297 |
| diff | Σ21 | x1x2 | 97% | 100% | -0.00379 | -0.00371 ± 7e-05 | -0.00385 | -0.00375 | -0.00378 |
| diff | Σ21 | x1²x2² | 97% | 100% | -0.00313 | -0.00307 ± 6e-05 | -0.00361 | -0.003 | -0.00304 |
| diff | Σ22 | x2² | 100% | 100% | +0.00281 | +0.00288 ± 2e-05 | +0.00283 | +0.003 | +0.00283 |
| diff | Σ22 | x1³x2 | 100% | 99% | +0.00587 | +0.00587 ± 4e-05 | +0.00588 | +0.006 | +0.00579 |
| diff | Σ22 | x1²x2² | 100% | 100% | -0.00566 | -0.00554 ± 4e-05 | -0.00561 | -0.006 | -0.00553 |
| diff | Σ22 | x1⁴x2² | 100% | 100% | +0.00289 | +0.00286 ± 1e-05 | +0.00289 | +0.003 | +0.00286 |
| diff | Σ22 | x1x2 | 99% | 99% | -0.00587 | -0.0057 ± 8e-05 | -0.00563 | -0.00597 | -0.00551 |

## lorenz

Sample projection vs exact symbolic coefficients (max relative difference, orders 0-1): drift b1: 2.8e-13, drift b3: 6.3e-12

Non-true terms selected in ≥ 50% of FD1 fits at Δt = 0.006 by PASTIS or robust PASTIS:

| target | col | term | PASTIS freq | robust freq | mean coef (PASTIS) | full LS pooled ± SE | full LS, mean of 1-traj fits | predicted (1st order) | predicted (2nd) |
|---|---|---|---|---|---|---|---|---|---|
| diff | Σ11 | sin²(x1)·sin²(x2) | 71% | 58% | +0.884 | +0.31 ± 0.007 | +0.314 | +0.106 | +0.106 |
| diff | Σ21 | 1 | 100% | 100% | +5.16 | +5.16 ± 0.008 | +5.17 | +5.12 | +5.12 |
| diff | Σ22 | sin(x1) | 34% | 50% | +0.671 | +0.434 ± 0.01 | +0.435 | +0.421 | +0.421 |
| diff | Σ31 | sin(x2)·sin(x3) | 100% | 100% | -3.45 | -3.49 ± 0.01 | -3.49 | -3.37 | -3.37 |
| diff | Σ31 | sin²(x1)·sin(x2)·sin(x3) | 100% | 100% | +6.97 | +6.95 ± 0.006 | +6.95 | +6.78 | +6.78 |
| diff | Σ32 | sin(x2)·sin(x3) | 100% | 100% | -2.56 | -2.62 ± 0.02 | -2.62 | -2.67 | -2.67 |
| diff | Σ32 | sin²(x1)·sin(x2)·sin(x3) | 100% | 100% | +5.22 | +5.21 ± 0.01 | +5.22 | +5.32 | +5.32 |
| diff | Σ32 | sin(x1) | 99% | 99% | -1.11 | -1.2 ± 0.008 | -1.2 | -1.09 | -1.09 |
| diff | Σ33 | sin(x1)·sin(x2) | 67% | 67% | +2.23 | +1.38 ± 0.02 | +1.39 | +0.727 | +0.727 |
| drift | b1 | x1x3 | 100% | 100% | -0.03 | -0.0357 ± 0.004 | -0.0242 | -0.03 | -0.03 |
| drift | b2 | x2x3 | 100% | 100% | -0.0335 | -0.0298 ± 0.002 | -0.0281 | -0.0303 | -0.0303 |
| drift | b2 | x1²x2 | 97% | 96% | -0.00308 | -0.00323 ± 0.0004 | -0.0033 | -0.00305 | -0.00305 |
| drift | b3 | x2² | 88% | 88% | +0.0308 | +0.03 ± 0.003 | +0.0302 | +0.03 | +0.03 |
| drift | b3 | x1² | 65% | 66% | +0.0923 | +0.0816 ± 0.006 | +0.0789 | +0.084 | +0.084 |
| drift | b3 | x1²x3 | 65% | 66% | -0.00313 | -0.00282 ± 0.0004 | -0.00241 | -0.003 | -0.003 |
