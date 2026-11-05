# Lorenz weak-form diffusion: bump x polynomial test functions (Nov 3)

Trajectory 459, WTr with the true drift fed, true-support least squares (diagnosis only; no selection). Rel err = ||c_hat - c|| / ||c|| per column. cond = condition number of the column-normalised diffusion A. Drift = WTr drift, max rel err over b1, b2, b3. Script: `weakform_lorenz_shapecheck.py`.

## dt = 0.001

| family / grid | K | Σ11 | Σ22 | Σ31 | Σ33 | max drift rel err | cond (diff) |
|---|---|---|---|---|---|---|---|
| order 0, 6^3 | 198 | 0.697 | 0.856 | 0.010 | 0.645 | 0.0012 | 9.8e+04 |
| order 1, 6^3 | 792 | 0.560 | 0.674 | 0.010 | 0.561 | 0.0015 | 5.0e+04 |
| order 2, 6^3 | 1386 | 0.428 | 0.490 | 0.009 | 0.502 | 0.0019 | 3.0e+04 |
| order 1, 12^3 | 3780 | 0.108 | 0.049 | 0.002 | 0.310 | 0.0020 | 3.9e+03 |
| strong (dictionary) | 35 | 0.005 | 0.006 | 0.000 | 0.005 | 0.0403 | 8.8e+02 |

## dt = 0.006

| family / grid | K | Σ11 | Σ22 | Σ31 | Σ33 | max drift rel err | cond (diff) |
|---|---|---|---|---|---|---|---|
| order 0, 6^3 | 198 | 0.525 | 0.926 | 0.043 | 0.783 | 0.0009 | 1.0e+05 |
| order 1, 6^3 | 792 | 0.640 | 0.544 | 0.038 | 0.880 | 0.0010 | 5.3e+04 |
| order 2, 6^3 | 1386 | 0.578 | 0.387 | 0.035 | 0.933 | 0.0012 | 3.4e+04 |
| order 1, 12^3 | 3780 | 0.229 | 0.561 | 0.000 | 0.258 | 0.0011 | 4.0e+03 |
| strong (dictionary) | 35 | 0.029 | 0.035 | 0.004 | 0.038 | 0.0436 | 1.2e+03 |

## What this says

Order 1 did not fix it. On the 6^3 grid at dt = 0.001 the errors on Σ11 / Σ22 / Σ33 only drop from 70 / 86 / 65% to 56 / 67 / 56%. At dt = 0.006 they get worse for Σ11 and Σ33 (53 → 64%, 78 → 88%) and better only for Σ22. Order 2 helps a bit more at dt = 0.001 (43 / 49 / 50%), but at dt = 0.006 Σ33 rises to 93%. Every weak 6^3 family is still 10–100x worse than the strong form (0.5–4%). The condition number falls by only 2–3x (1e5 → 3e4), against 1e3 for the strong form. A finer grid matters more than the test-function shape: on 12^3, order 1 (11 / 5 / 31% at dt = 0.001) is about the same as order 0 on 12^3 from the gridcheck (8 / 13 / 29%). Drift is unchanged by the new test functions (max error 0.09–0.20%).
