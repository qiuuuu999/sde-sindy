# Key numbers (weak form, Oct 24 run; Lorenz reduced run Oct 25-26)

## % exact, averaged over Δt ≤ 0.01 (100 resamples each; Lorenz: the 10 resamples and 4 Δt ≤ 0.01 of the reduced run, strong form on the same ones)

| system | target | estimator weak / strong | strong plain | strong robust | weak plain | weak PASTIS_h | weak weighted | weak BIC |
|---|---|---|---|---|---|---|---|---|
| double_well | drift | WF1 / FD1 | 75 | 100 | 33 | 100 | 100 | 24 |
| double_well | drift | WF2 / FD2 | 91 | 99 | 56 | 100 | 100 | 43 |
| double_well | drift | WTr / Trap | 78 | 100 | 35 | 100 | 100 | 25 |
| double_well | diff | WF1 / FD1 | 0 | 74 | 23 | 83 | 90 | 16 |
| double_well | diff | WF2 / FD2 | 4 | 86 | 43 | 93 | 98 | 33 |
| double_well | diff | WDS / DS | 1 | 98 | 28 | 93 | 99 | 19 |
| double_well | diff | WTr / Trap | 2 | 95 | 28 | 93 | 99 | 20 |
| vdp | drift | WF1 / FD1 | 94 | 95 | 5 | 100 | 96 | 5 |
| vdp | drift | WF2 / FD2 | 100 | 100 | 7 | 100 | 100 | 7 |
| vdp | drift | WTr / Trap | 95 | 100 | 7 | 100 | 100 | 7 |
| vdp | diff | WF1 / FD1 | 0 | 0 | 0 | 0 | 0 | 0 |
| vdp | diff | WF2 / FD2 | 87 | 100 | 3 | 98 | 95 | 3 |
| vdp | diff | WDS / DS | 27 | 78 | 1 | 67 | 81 | 1 |
| vdp | diff | WTr / Trap | 56 | 100 | 2 | 98 | 100 | 2 |
| lorenz | drift | WF1 / FD1 | 50 | 50 | 0 | 50 | 50 | 0 |
| lorenz | drift | WF2 / FD2 | 100 | 100 | 0 | 100 | 100 | 0 |
| lorenz | drift | WTr / Trap | 100 | 100 | 0 | 100 | 100 | 0 |
| lorenz | diff | WF1 / FD1 | 0 | 0 | 0 | 0 | 0 | 0 |
| lorenz | diff | WF2 / FD2 | 75 | 75 | 0 | 0 | 0 | 0 |
| lorenz | diff | WDS / DS | 42 | 52 | 0 | 0 | 0 | 0 |
| lorenz | diff | WTr / Trap | 100 | 100 | 0 | 0 | 0 | 0 |

## Double-well diffusion: % exact averaged over Δt ≤ 0.01, by grid

| grid | estimator | plain | PASTIS_h | weighted | BIC | median coef err (PASTIS_h) |
|---|---|---|---|---|---|---|
| main | WF1 | 23 | 83 | 90 | 16 | 1.71% |
| main | WF2 | 43 | 93 | 98 | 33 | 0.42% |
| main | WDS | 28 | 93 | 99 | 19 | 1.40% |
| main | WTr | 28 | 93 | 99 | 20 | 0.33% |
| wide | WF1 | 18 | 69 | 93 | 13 | 1.88% |
| wide | WF2 | 70 | 96 | 100 | 60 | 0.36% |
| wide | WDS | 50 | 96 | 100 | 39 | 1.41% |
| wide | WTr | 54 | 97 | 100 | 43 | 0.31% |
| paperh | WF1 | 0 | 72 | 90 | 0 | 1.75% |
| paperh | WF2 | 0 | 91 | 98 | 0 | 0.40% |
| paperh | WDS | 0 | 92 | 98 | 0 | 1.40% |
| paperh | WTr | 0 | 93 | 99 | 0 | 0.32% |

## Median relative coefficient error at the finest Δt and at Δt ≈ 0.02 (weak weighted vs strong robust; weak PASTIS_h vs strong plain)

| system | target | weak / strong | Δt | strong plain | weak PASTIS_h | strong robust | weak weighted |
|---|---|---|---|---|---|---|---|
| double_well | drift | WF1 / FD1 | 0.002 | 1.90% | 1.72% | 1.62% | 1.72% |
| double_well | drift | WF2 / FD2 | 0.002 | 1.41% | 1.87% | 1.36% | 1.87% |
| double_well | drift | WTr / Trap | 0.002 | 1.50% | 1.97% | 1.43% | 1.97% |
| double_well | diff | WF1 / FD1 | 0.002 | 6.35% | 0.65% | 1.83% | 0.65% |
| double_well | diff | WF2 / FD2 | 0.002 | 5.49% | 0.31% | 0.51% | 0.31% |
| double_well | diff | WDS / DS | 0.002 | 1.88% | 0.57% | 0.72% | 0.57% |
| double_well | diff | WTr / Trap | 0.002 | 8.03% | 0.23% | 0.38% | 0.23% |
| double_well | drift | WF1 / FD1 | 0.02 | 5.42% | 5.70% | 13.65% | 5.59% |
| double_well | drift | WF2 / FD2 | 0.02 | 2.74% | 2.01% | 2.69% | 2.01% |
| double_well | drift | WTr / Trap | 0.02 | 1.79% | 1.76% | 1.68% | 1.76% |
| double_well | diff | WF1 / FD1 | 0.02 | 6.69% | 6.69% | 5.88% | 6.70% |
| double_well | diff | WF2 / FD2 | 0.02 | 8.05% | 1.64% | 7.72% | 2.00% |
| double_well | diff | WDS / DS | 0.02 | 5.59% | 5.72% | 5.60% | 5.73% |
| double_well | diff | WTr / Trap | 0.02 | 2.41% | 0.87% | 1.91% | 0.85% |
| vdp | drift | WF1 / FD1 | 0.0002 | 0.82% | 0.80% | 0.81% | 0.80% |
| vdp | drift | WF2 / FD2 | 0.0002 | 0.81% | 0.80% | 0.81% | 0.80% |
| vdp | drift | WTr / Trap | 0.0002 | 0.81% | 0.80% | 0.81% | 0.80% |
| vdp | diff | WF1 / FD1 | 0.0002 | 0.33% | 0.29% | 0.33% | 0.33% |
| vdp | diff | WF2 / FD2 | 0.0002 | 0.15% | 0.13% | 0.14% | 0.13% |
| vdp | diff | WDS / DS | 0.0002 | 0.15% | 0.10% | 0.12% | 0.10% |
| vdp | diff | WTr / Trap | 0.0002 | 0.15% | 0.10% | 0.12% | 0.10% |
| vdp | drift | WF1 / FD1 | 0.02 | 2.89% | 2.38% | 2.84% | 2.72% |
| vdp | drift | WF2 / FD2 | 0.02 | 0.83% | 0.83% | 0.83% | 0.83% |
| vdp | drift | WTr / Trap | 0.02 | 0.83% | 0.81% | 0.82% | 0.81% |
| vdp | diff | WF1 / FD1 | 0.02 | 28.11% | 27.10% | 26.78% | 27.07% |
| vdp | diff | WF2 / FD2 | 0.02 | 5.28% | 2.23% | 4.51% | 2.18% |
| vdp | diff | WDS / DS | 0.02 | 2.91% | 2.50% | 2.90% | 2.82% |
| vdp | diff | WTr / Trap | 0.02 | 1.43% | 1.16% | 1.15% | 1.16% |
| lorenz | drift | WF1 / FD1 | 0.0002 | 0.18% | 0.24% | 0.18% | 0.24% |
| lorenz | drift | WF2 / FD2 | 0.0002 | 0.13% | 0.12% | 0.13% | 0.12% |
| lorenz | drift | WTr / Trap | 0.0002 | 0.13% | 0.12% | 0.13% | 0.12% |
| lorenz | diff | WF1 / FD1 | 0.0002 | 33.49% | 7687.11% | 33.65% | 47348.73% |
| lorenz | diff | WF2 / FD2 | 0.0002 | 0.23% | 87.97% | 0.23% | 87.97% |
| lorenz | diff | WDS / DS | 0.0002 | 0.28% | 86.19% | 0.25% | 86.19% |
| lorenz | diff | WTr / Trap | 0.0002 | 0.17% | 86.36% | 0.17% | 86.36% |
| lorenz | drift | WF1 / FD1 | 0.02 | 16.50% | 17.94% | 16.50% | 18.13% |
| lorenz | drift | WF2 / FD2 | 0.02 | 1.27% | 1.53% | 1.27% | 1.53% |
| lorenz | drift | WTr / Trap | 0.02 | 0.35% | 0.51% | 0.35% | 7.56% |
| lorenz | diff | WF1 / FD1 | 0.02 | 3311.69% | 7953.24% | 3316.33% | 2630256.84% |
| lorenz | diff | WF2 / FD2 | 0.02 | 581.90% | 100.00% | 583.25% | 1308246.49% |
| lorenz | diff | WDS / DS | 0.02 | 34.36% | 1008.87% | 35.59% | 978.14% |
| lorenz | diff | WTr / Trap | 0.02 | 6.91% | 544.13% | 6.91% | 254.67% |

## Extra terms: fixed (bias) or random? Terms selected in ≥ 50% of resamples by weighted PASTIS

fixed = selected in ≥ 80% with |mean| ≥ 3 sd. pred = first-order FD1 bias prediction from results/pastis/<system>_fd1_bias.csv (same term, same Δt) where available.

| system | Δt | target | col | weak estimator | term | freq | mean ± sd | fixed? | FD1 pred (1st order) |
|---|---|---|---|---|---|---|---|---|---|
| double_well | 0.02 | diff | Σ11 | WF1 | x1⁶ | 79% | +0.00895 ± 0.0006 | no | +0.00699 |
| vdp | 0.006 | diff | Σ21 | WF1 | x1x2 | 100% | -0.00368 ± 0.0002 | yes | -0.00375 |
| vdp | 0.006 | diff | Σ21 | WF1 | x2² | 100% | +0.0029 ± 0.0001 | yes | +0.00297 |
| vdp | 0.006 | diff | Σ21 | WF1 | x1²x2² | 100% | -0.00306 ± 0.0001 | yes | -0.003 |
| vdp | 0.006 | diff | Σ22 | WF1 | x1x2 | 100% | -0.00552 ± 0.0005 | yes | -0.00597 |
| vdp | 0.006 | diff | Σ22 | WF1 | x2² | 100% | +0.00275 ± 0.0003 | yes | +0.003 |
| vdp | 0.006 | diff | Σ22 | WF1 | x1³x2 | 100% | +0.00581 ± 0.0002 | yes | +0.006 |
| vdp | 0.006 | diff | Σ22 | WF1 | x1²x2² | 100% | -0.00589 ± 0.0004 | yes | -0.006 |
| vdp | 0.006 | diff | Σ22 | WF1 | x1⁴x2² | 100% | +0.003 ± 0.0002 | yes | +0.003 |
| vdp | 0.02 | drift | b2 | WF1 | x1x2² | 88% | -0.0326 ± 0.006 | yes | -0.02 |
| vdp | 0.02 | diff | Σ21 | WF1 | x1x2 | 100% | -0.0122 ± 0.0006 | yes | -0.0125 |
| vdp | 0.02 | diff | Σ21 | WF1 | x2² | 100% | +0.00952 ± 0.0003 | yes | +0.00989 |
| vdp | 0.02 | diff | Σ21 | WF1 | x1²x2² | 100% | -0.0101 ± 0.0004 | yes | -0.01 |
| vdp | 0.02 | diff | Σ22 | WF1 | x1x2 | 100% | -0.0176 ± 0.002 | yes | -0.0199 |
| vdp | 0.02 | diff | Σ22 | WF1 | x2² | 100% | +0.00889 ± 0.0005 | yes | +0.01 |
| vdp | 0.02 | diff | Σ22 | WF1 | x1³x2 | 100% | +0.0188 ± 0.0009 | yes | +0.02 |
| vdp | 0.02 | diff | Σ22 | WF1 | x1²x2² | 100% | -0.0183 ± 0.001 | yes | -0.02 |
| vdp | 0.02 | diff | Σ22 | WF1 | x1⁴x2² | 100% | +0.0097 ± 0.0005 | yes | +0.01 |
| vdp | 0.02 | diff | Σ22 | WF2 | x1³x2 | 53% | +0.00158 ± 0.0008 | no | +0.02 |
| vdp | 0.02 | diff | Σ22 | WF2 | x1³x2³ | 61% | -0.000762 ± 0.0002 | no | +3.59e-17 |
| vdp | 0.02 | diff | Σ21 | WDS | x1x2 | 96% | -0.00257 ± 0.0006 | yes | -0.0125 |
| vdp | 0.02 | diff | Σ21 | WDS | x1x2² | 77% | -0.00135 ± 0.0003 | no | -0.0015 |
| lorenz | 0.006 | drift | b1 | WF1 | x1x3 | 100% | -0.0304 ± 0.001 | yes | -0.03 |
| lorenz | 0.006 | drift | b2 | WF1 | x2x3 | 100% | -0.0329 ± 0.0008 | yes | -0.0303 |
| lorenz | 0.006 | drift | b2 | WF1 | x1²x2 | 100% | -0.0032 ± 0.0001 | yes | -0.00305 |
| lorenz | 0.006 | drift | b3 | WF1 | x2² | 80% | +0.0457 ± 0.006 | yes | +0.03 |
| lorenz | 0.006 | drift | b3 | WF1 | x1⁴ | 80% | -0.000199 ± 3e-05 | yes | +0 |
| lorenz | 0.006 | diff | Σ11 | WF1 | sin²(x1)·sin(x3) | 50% | +293 ± 3e+02 | no | -0.0238 |
| lorenz | 0.006 | diff | Σ11 | WF1 | sin²(x2)·sin(x3) | 50% | +402 ± 1e+03 | no | +0.0213 |
| lorenz | 0.006 | diff | Σ11 | WF1 | sin³(x1)·sin(x2) | 60% | +1.26e+03 ± 4e+02 | no | +0.43 |
| lorenz | 0.006 | diff | Σ11 | WF1 | sin²(x1)·sin²(x2) | 70% | +728 ± 3e+02 | no | +0.106 |
| lorenz | 0.006 | diff | Σ11 | WF1 | sin²(x1)·sin²(x3) | 50% | +870 ± 1e+03 | no | +0.342 |
| lorenz | 0.006 | diff | Σ11 | WF1 | sin(x1)·sin³(x2) | 70% | +201 ± 2e+03 | no | +0.00918 |
| lorenz | 0.006 | diff | Σ21 | WF1 | sin(x3) | 50% | -435 ± 2e+03 | no | -0.0768 |
| lorenz | 0.006 | diff | Σ21 | WF1 | sin(x1)·sin(x2) | 50% | -2.49e+03 ± 1e+03 | no | -0.179 |
| lorenz | 0.006 | diff | Σ21 | WF1 | sin(x1)·sin(x3) | 50% | +0.318 ± 2e+03 | no | +0.213 |
| lorenz | 0.006 | diff | Σ21 | WF1 | sin²(x3) | 80% | -1.32e+03 ± 3e+03 | no | -0.102 |
| lorenz | 0.006 | diff | Σ21 | WF1 | sin³(x3) | 60% | +178 ± 3e+03 | no | +0.12 |
| lorenz | 0.006 | diff | Σ21 | WF1 | sin³(x1)·sin(x2) | 60% | +2.4e+03 ± 1e+03 | no | +0.303 |
| lorenz | 0.006 | diff | Σ21 | WF1 | sin(x1)·sin³(x2) | 50% | +1.14e+03 ± 2e+03 | no | -0.0939 |
| lorenz | 0.006 | diff | Σ22 | WF1 | sin(x1)·sin(x2) | 50% | -3.24e+03 ± 7e+03 | no | -0.567 |
| lorenz | 0.006 | diff | Σ22 | WF1 | sin³(x1)·sin(x2) | 50% | +3.32e+03 ± 4e+03 | no | +0.608 |
| lorenz | 0.006 | diff | Σ22 | WF1 | sin(x1)·sin³(x2) | 50% | +4.3e+03 ± 7e+03 | no | -0.229 |
| lorenz | 0.006 | diff | Σ22 | WF1 | sin(x1)·sin(x2)·sin²(x3) | 60% | -4.12e+03 ± 5e+03 | no | +0.252 |
| lorenz | 0.006 | diff | Σ22 | WF1 | sin⁴(x2) | 60% | -639 ± 1e+04 | no | +0.518 |
| lorenz | 0.006 | diff | Σ22 | WF1 | sin³(x2)·sin(x3) | 60% | +30.9 ± 7e+03 | no | +0.113 |
| lorenz | 0.006 | diff | Σ31 | WF1 | sin(x1)·sin²(x2) | 50% | -266 ± 2e+03 | no | -0.127 |
| lorenz | 0.006 | diff | Σ31 | WF1 | sin(x1)·sin²(x3) | 70% | +260 ± 2e+03 | no | +0.0053 |
| lorenz | 0.006 | diff | Σ31 | WF1 | sin³(x1)·sin(x3) | 60% | -335 ± 3e+03 | no | +0.104 |
| lorenz | 0.006 | diff | Σ31 | WF1 | sin²(x1)·sin(x2)·sin(x3) | 100% | +155 ± 7e+01 | no | +6.78 |
| lorenz | 0.006 | diff | Σ31 | WF1 | sin(x1)·sin²(x2)·sin(x3) | 50% | -102 ± 4e+03 | no | -0.102 |
| lorenz | 0.006 | diff | Σ32 | WF1 | 1 | 50% | -243 ± 6e+02 | no | -0.0217 |
| lorenz | 0.006 | diff | Σ32 | WF1 | sin(x1) | 60% | -2.57e+03 ± 1e+03 | no | -1.09 |
| lorenz | 0.006 | diff | Σ32 | WF1 | sin(x1)·sin²(x2) | 50% | -349 ± 1e+03 | no | -0.073 |
| lorenz | 0.006 | diff | Σ32 | WF1 | sin(x1)·sin²(x3) | 50% | +1.22e+03 ± 2e+03 | no | -0.00184 |
| lorenz | 0.006 | diff | Σ32 | WF1 | sin(x2)·sin²(x3) | 80% | +774 ± 2e+03 | no | +0.0617 |
| lorenz | 0.006 | diff | Σ32 | WF1 | sin²(x1)·sin(x2)·sin(x3) | 60% | +107 ± 1e+02 | no | +5.32 |
| lorenz | 0.006 | diff | Σ32 | WF1 | sin(x1)·sin³(x2) | 50% | -862 ± 2e+03 | no | -0.0997 |
| lorenz | 0.006 | diff | Σ33 | WF1 | sin²(x3) | 50% | +2.66e+03 ± 8e+03 | no | +0.0286 |
| lorenz | 0.006 | diff | Σ33 | WF1 | sin²(x1)·sin²(x2) | 50% | +1.69e+03 ± 3e+03 | no | -0.0898 |
| lorenz | 0.006 | diff | Σ33 | WF1 | sin(x1)·sin³(x2) | 50% | -4.91e+03 ± 5e+03 | no | +0.0141 |
| lorenz | 0.006 | diff | Σ33 | WF1 | sin(x1)·sin(x2)·sin²(x3) | 50% | +1.09e+03 ± 3e+03 | no | -0.049 |
| lorenz | 0.006 | diff | Σ31 | WF2 | sin²(x1)·sin(x2) | 50% | -7.07 ± 2 | no | -0.177 |
| lorenz | 0.006 | diff | Σ31 | WF2 | sin(x1)·sin²(x3) | 50% | -66.5 ± 1e+02 | no | +0.0053 |
| lorenz | 0.006 | diff | Σ31 | WF2 | sin²(x1)·sin(x2)·sin(x3) | 60% | +7.46 ± 3 | no | +6.78 |
| lorenz | 0.006 | diff | Σ31 | WDS | sin(x1)·sin²(x3) | 50% | +1.54 ± 0.3 | no | +0.0053 |
| lorenz | 0.006 | diff | Σ11 | WTr | sin³(x2) | 50% | +1.76 ± 0.7 | no | +0.0125 |
| lorenz | 0.02 | drift | b1 | WF1 | x1x3 | 100% | -0.0936 ± 0.004 | yes | -0.1 |
| lorenz | 0.02 | drift | b1 | WF1 | x1x2²x3 | 50% | -2.28e-05 ± 3e-06 | no | +0 |
| lorenz | 0.02 | drift | b2 | WF1 | x2x3 | 100% | -0.0765 ± 0.03 | no | -0.101 |
| lorenz | 0.02 | drift | b2 | WF1 | x1²x2 | 100% | -0.011 ± 0.004 | no | -0.0102 |
| lorenz | 0.02 | drift | b3 | WF1 | x1x2x3 | 90% | -0.00853 ± 0.004 | no | +0 |
| lorenz | 0.02 | drift | b3 | WF1 | x1²x3² | 60% | -5.19e-05 ± 1e-05 | no | +0 |
| lorenz | 0.02 | drift | b1 | WF2 | x1³ | 50% | +0.00227 ± 0.0002 | no | +0 |
| lorenz | 0.02 | drift | b1 | WF2 | x1²x2 | 50% | +0.00196 ± 0.0002 | no | +0 |
| lorenz | 0.02 | drift | b1 | WF2 | x1x3³ | 50% | -1.41e-05 ± 1e-06 | no | +0 |
| lorenz | 0.02 | drift | b2 | WF2 | x1x2² | 100% | +0.00405 ± 0.0001 | yes | +5.02e-05 |
| lorenz | 0.02 | drift | b2 | WF2 | x1²x2x3 | 100% | -0.000211 ± 7e-06 | yes | +3.52e-06 |
| lorenz | 0.02 | drift | b3 | WF2 | x1x2x3 | 80% | +0.00326 ± 0.0006 | yes | +0 |
| lorenz | 0.02 | drift | b3 | WF2 | x1⁴ | 80% | -0.000368 ± 2e-05 | yes | +0 |
| lorenz | 0.02 | drift | b3 | WF2 | x1²x2² | 60% | +0.000259 ± 4e-05 | no | +0 |
| lorenz | 0.02 | drift | b2 | WTr | x2x3 | 60% | -0.0358 ± 0.002 | no | -0.101 |
| lorenz | 0.02 | drift | b3 | WTr | x2²x3 | 50% | +0.000818 ± 0.0002 | no | +0 |
| lorenz | 0.02 | diff | Σ11 | WF1 | sin(x1)·sin(x2) | 60% | -2.91e+03 ± 3e+03 | no | -1.06 |
| lorenz | 0.02 | diff | Σ11 | WF1 | sin(x1)·sin(x3) | 50% | +1.62e+03 ± 3e+03 | no | +0.795 |
| lorenz | 0.02 | diff | Σ11 | WF1 | sin³(x1)·sin(x2) | 50% | +3e+03 ± 2e+03 | no | +1.43 |
| lorenz | 0.02 | diff | Σ11 | WF1 | sin²(x1)·sin²(x2) | 80% | +2.15e+03 ± 2e+03 | no | +0.354 |
| lorenz | 0.02 | diff | Σ11 | WF1 | sin²(x2)·sin²(x3) | 50% | +773 ± 3e+03 | no | -0.0822 |
| lorenz | 0.02 | diff | Σ11 | WF1 | sin⁴(x3) | 50% | +4.85e+03 ± 6e+03 | no | -0.0844 |
| lorenz | 0.02 | diff | Σ21 | WF1 | sin(x3) | 50% | +295 ± 3e+03 | no | -0.256 |
| lorenz | 0.02 | diff | Σ21 | WF1 | sin(x1)·sin(x2) | 50% | -4.75e+03 ± 3e+03 | no | -0.597 |
| lorenz | 0.02 | diff | Σ21 | WF1 | sin²(x2)·sin(x3) | 50% | +607 ± 4e+03 | no | +0.0667 |
| lorenz | 0.02 | diff | Σ21 | WF1 | sin³(x1)·sin(x2) | 50% | +3.94e+03 ± 2e+03 | no | +1.01 |
| lorenz | 0.02 | diff | Σ21 | WF1 | sin(x1)·sin³(x2) | 50% | +2.99e+03 ± 6e+03 | no | -0.313 |
| lorenz | 0.02 | diff | Σ21 | WF1 | sin⁴(x2) | 60% | -2.27e+03 ± 6e+03 | no | +0.766 |
| lorenz | 0.02 | diff | Σ22 | WF1 | sin(x1) | 50% | -6.89e+03 ± 8e+03 | no | +1.4 |
| lorenz | 0.02 | diff | Σ22 | WF1 | sin²(x2) | 60% | -6.42e+03 ± 1e+04 | no | -3.83 |
| lorenz | 0.02 | diff | Σ22 | WF1 | sin²(x1)·sin²(x3) | 50% | +2.05e+03 ± 9e+03 | no | +2 |
| lorenz | 0.02 | diff | Σ22 | WF1 | sin(x1)·sin³(x2) | 60% | +8e+03 ± 1e+04 | no | -0.763 |
| lorenz | 0.02 | diff | Σ22 | WF1 | sin(x1)·sin(x2)·sin²(x3) | 60% | -4.93e+03 ± 2e+04 | no | +0.839 |
| lorenz | 0.02 | diff | Σ31 | WF1 | sin(x1)·sin²(x2) | 50% | +1.57e+03 ± 5e+03 | no | -0.425 |
| lorenz | 0.02 | diff | Σ31 | WF1 | sin²(x1)·sin(x2)·sin(x3) | 100% | +435 ± 2e+02 | no | +22.6 |
| lorenz | 0.02 | diff | Σ32 | WF1 | sin²(x1) | 50% | +42.4 ± 9e+03 | no | +0.85 |
| lorenz | 0.02 | diff | Σ32 | WF1 | sin(x2)·sin(x3) | 80% | +2.89e+03 ± 7e+03 | no | -8.89 |
| lorenz | 0.02 | diff | Σ32 | WF1 | sin(x1)·sin²(x2) | 70% | -371 ± 4e+03 | no | -0.243 |
| lorenz | 0.02 | diff | Σ32 | WF1 | sin³(x1)·sin(x2) | 50% | -1.14e+03 ± 9e+03 | no | -0.47 |
| lorenz | 0.02 | diff | Σ32 | WF1 | sin(x1)·sin³(x2) | 50% | +2.63e+03 ± 5e+03 | no | -0.332 |
| lorenz | 0.02 | diff | Σ32 | WF1 | sin³(x2)·sin(x3) | 50% | +1.3e+03 ± 1e+04 | no | +0.271 |
| lorenz | 0.02 | diff | Σ33 | WF1 | sin(x1)·sin(x3) | 60% | +243 ± 2e+04 | no | +2.16 |
| lorenz | 0.02 | diff | Σ33 | WF1 | sin²(x2)·sin(x3) | 50% | -2.3e+03 ± 6e+03 | no | +0.378 |
| lorenz | 0.02 | diff | Σ33 | WF1 | sin(x2)·sin²(x3) | 60% | -4.76e+03 ± 9e+03 | no | +0.128 |
| lorenz | 0.02 | diff | Σ33 | WF1 | sin³(x1)·sin(x2) | 60% | +4.15e+03 ± 2e+04 | no | +5.21 |
| lorenz | 0.02 | diff | Σ33 | WF1 | sin³(x1)·sin(x3) | 50% | +7.59e+03 ± 2e+04 | no | -1.56 |
| lorenz | 0.02 | diff | Σ33 | WF1 | sin³(x2)·sin(x3) | 50% | +6.24e+03 ± 2e+04 | no | +0.208 |
| lorenz | 0.02 | diff | Σ11 | WF2 | sin(x1)·sin(x2) | 50% | +393 ± 1e+03 | no | -1.06 |
| lorenz | 0.02 | diff | Σ11 | WF2 | sin(x2)·sin(x3) | 50% | +492 ± 1e+03 | no | -0.83 |
| lorenz | 0.02 | diff | Σ11 | WF2 | sin²(x3) | 50% | +757 ± 1e+03 | no | -0.316 |
| lorenz | 0.02 | diff | Σ11 | WF2 | sin²(x2)·sin(x3) | 50% | -354 ± 6e+02 | no | +0.0709 |
| lorenz | 0.02 | diff | Σ11 | WF2 | sin³(x2)·sin(x3) | 70% | -313 ± 1e+03 | no | +0.518 |
| lorenz | 0.02 | diff | Σ11 | WF2 | sin(x2)·sin³(x3) | 50% | +8.33 ± 1e+03 | no | +0.0285 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin(x1) | 70% | +421 ± 1e+03 | no | +0.627 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin(x3) | 70% | +215 ± 2e+03 | no | -0.256 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin(x1)·sin(x2) | 50% | -103 ± 2e+03 | no | -0.597 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin²(x3) | 50% | +510 ± 3e+03 | no | -0.339 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin(x2)·sin²(x3) | 50% | +65.4 ± 1e+03 | no | +0.0327 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin³(x3) | 50% | -588 ± 2e+03 | no | +0.401 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin²(x1)·sin²(x2) | 50% | +1.14e+03 ± 1e+03 | no | +0.527 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin(x1)·sin³(x2) | 50% | -473 ± 3e+03 | no | -0.313 |
| lorenz | 0.02 | diff | Σ21 | WF2 | sin(x1)·sin(x2)·sin²(x3) | 60% | +567 ± 2e+03 | no | +0.602 |
| lorenz | 0.02 | diff | Σ22 | WF2 | sin²(x2) | 50% | +244 ± 6e+03 | no | -3.83 |
| lorenz | 0.02 | diff | Σ22 | WF2 | sin³(x1)·sin(x3) | 60% | -3.26e+03 ± 2e+03 | no | +1.54 |
| lorenz | 0.02 | diff | Σ22 | WF2 | sin(x1)·sin³(x3) | 60% | -2.38e+03 ± 5e+03 | no | +0.282 |
| lorenz | 0.02 | diff | Σ31 | WF2 | sin(x2)·sin(x3) | 50% | -1.02e+03 ± 3e+03 | no | -11.2 |
| lorenz | 0.02 | diff | Σ31 | WF2 | sin²(x3) | 60% | +2.16e+03 ± 4e+03 | no | -0.0596 |
| lorenz | 0.02 | diff | Σ31 | WF2 | sin⁴(x3) | 60% | -1.22e+03 ± 3e+03 | no | +0.0459 |
| lorenz | 0.02 | diff | Σ32 | WF2 | 1 | 50% | -1.03e+03 ± 9e+02 | no | -0.0723 |
| lorenz | 0.02 | diff | Σ32 | WF2 | sin(x2)·sin(x3) | 50% | -3.09e+03 ± 6e+03 | no | -8.89 |
| lorenz | 0.02 | diff | Σ32 | WF2 | sin²(x3) | 70% | +3.16e+03 ± 5e+03 | no | -0.0671 |
| lorenz | 0.02 | diff | Σ32 | WF2 | sin(x1)·sin²(x2) | 50% | +340 ± 2e+03 | no | -0.243 |
| lorenz | 0.02 | diff | Σ32 | WF2 | sin²(x1)·sin(x2)·sin(x3) | 60% | +298 ± 3e+02 | no | +17.7 |
| lorenz | 0.02 | diff | Σ32 | WF2 | sin(x2)·sin³(x3) | 70% | +2.44e+03 ± 5e+03 | no | -0.178 |
| lorenz | 0.02 | diff | Σ33 | WF2 | sin(x1)·sin(x2) | 50% | +5.17e+03 ± 6e+03 | no | +2.42 |
| lorenz | 0.02 | diff | Σ33 | WF2 | sin²(x2)·sin(x3) | 50% | +950 ± 4e+03 | no | +0.378 |
| lorenz | 0.02 | diff | Σ33 | WF2 | sin²(x1)·sin²(x2) | 60% | -418 ± 3e+03 | no | -0.299 |
| lorenz | 0.02 | diff | Σ33 | WF2 | sin(x1)·sin³(x2) | 60% | -2.64e+03 ± 8e+03 | no | +0.0469 |
| lorenz | 0.02 | diff | Σ31 | WDS | sin(x1)·sin²(x3) | 70% | +4 ± 1e+01 | no | +0.0177 |

