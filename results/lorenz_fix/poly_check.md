# Bump x polynomial on the 10 cached Lorenz trajectories

Setup exactly as `diagnosis.md`: trajectories 450-459 from `cache/`, WTr diffusion with the true drift fed, true-support least squares, relative error per column. Every number is the **median over the 10 trajectories**. cond = condition number of the column-normalised A on the true support of Σ11 (median). max drift err = max over b1-b3 of the WTr drift error (median).

Reproduction check, trajectory 459, dt = 0.001 (must equal `results/weakform/lorenz_shapecheck.md`): box_6: 0.697 / 0.856 / 0.010 / 0.645; poly_6_1: 0.560 / 0.674 / 0.010 / 0.561; poly_6_2: 0.428 / 0.490 / 0.009 / 0.502

## dt = 0.001

| test functions | rows K | Σ11 | Σ22 | Σ31 | Σ33 | max drift err | cond (Σ11 support) |
|---|---|---|---|---|---|---|---|
| strong (dictionary as instrument) | 35 | 0.6% | 0.3% | 0.1% | 0.7% | 3.05% | 16 |
| bumps 6^3, order 0 | 198 | 34.4% | 33.1% | 1.2% | 31.7% | 0.12% | 843 |
| bumps 6^3 x Legendre, order 1 | 792 | 29.0% | 29.1% | 0.9% | 26.9% | 0.13% | 618 |
| bumps 6^3 x Legendre, order 2 | 1386 | 28.1% | 29.7% | 0.7% | 24.8% | 0.14% | 534 |
| bumps 12^3, order 0 | 945 | 14.9% | 18.3% | 0.1% | 18.4% | 0.13% | 223 |

## dt = 0.006

| test functions | rows K | Σ11 | Σ22 | Σ31 | Σ33 | max drift err | cond (Σ11 support) |
|---|---|---|---|---|---|---|---|
| strong (dictionary as instrument) | 35 | 2.7% | 3.1% | 0.4% | 2.5% | 3.02% | 18 |
| bumps 6^3, order 0 | 198 | 134.3% | 56.2% | 6.0% | 72.1% | 0.13% | 860 |
| bumps 6^3 x Legendre, order 1 | 792 | 108.0% | 51.2% | 4.5% | 67.6% | 0.12% | 630 |
| bumps 6^3 x Legendre, order 2 | 1386 | 66.0% | 37.0% | 3.7% | 54.9% | 0.13% | 541 |
| bumps 12^3, order 0 | 945 | 35.2% | 32.9% | 0.3% | 33.6% | 0.12% | 224 |
