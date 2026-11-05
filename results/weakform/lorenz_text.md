**Lorenz drift: weak = strong.**
* WF2 and WTr are 100% exact at Δt ≤ 0.006 under both PASTIS_h and weighted PASTIS, as are strong FD2 and Trap.
* Median coefficient error is 0.12% (weak) vs 0.13% (strong).
* WF1 drift has the same predicted FD1 bias terms as FD1. For example, x1x3 in b1 at Δt = 0.006: −0.0304 fitted vs −0.030 predicted.

**Lorenz diffusion: the weak form fails, because of the test functions.**
* Every weak estimator and rule gives 0% exact at every Δt, with coefficient error ≥ 86%.
* Strong Trap is 100% exact with 0.17% error.
* The Lorenz diffusion dictionary is made of sin(xᵢ) monomials, period 2π ≈ 6.3. The main-grid bumps have width 6.2–7.9.
* Averaged over such a bump, sin²(x) → ½ and sin⁴(x) → ⅜. The constant, sin² and sin⁴ columns become nearly collinear, so the rows cannot separate them.
* **This holds even when the true terms are given.** Least squares on the true support only, on one trajectory at Δt = 0.001, gives these relative errors:

| grid | bumps K | Σ11 | Σ22 | Σ33 | condition number |
|---|---|---|---|---|---|
| main, 6 per axis | 198 | 70% | 86% | 65% | 1e5 |
| 12 per axis | 945 | 8% | 13% | 29% | 6e3 |
| 18 per axis | 2,191 | 10% | 12% | 25% | 3e3 |
| strong form | — | 0.5% | 0.6% | 0.5% | 9e2 |

* **What this means.** Finer bumps help by about 7×, but even then the weak form is 20–50× less accurate than the strong form on this dictionary.
* A spatial weak form needs test functions narrower than the length scale of the dictionary. For oscillatory dictionaries that costs thousands of rows. This is a limitation of spatial test functions with a sin dictionary, not a bug.
* Weighted PASTIS is not the cause: PASTIS_h, which has a free noise scale, fails in the same way.
