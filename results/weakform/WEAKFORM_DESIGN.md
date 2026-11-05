# Weak-form design note (Oct 24 2026)

Goal: a weak-form version of the notebook 04 comparison, and an answer to the double-well (DW) question. Plain PASTIS fails on DW diffusion. Is that (A) a finite-differencing artefact, or (B) something more basic about the noisy tail data?

Code:
- `src/weakform.py`
- `run_weakform.py` (driver)
- `weakform_checks.py` (Phase 1)
- `weakform_noise.py` (Phase 3)
- `make_weakform_outputs.py` (tables and figures)
- `make_notebook_05.py`

## 1. What the paper does, and what is implemented

**Eshwar & Honnavar, arXiv:2603.20904 (Sec. 3.4–3.7, Alg. 1)**
- The test functions are *spatial* Gaussian kernels K_j(x) = exp(−|x − x_j|²/2h²).
- They are evaluated at the **left end point** X_n and used as **weights** on the raw increments.
- Drift: B_j = Σ_n K_j(X_n) ΔX_n ≈ Δt Σ_n K_j(X_n) Θ(X_n) c.
- Diffusion: Q_j = Σ_n K_j(X_n) ΔX_n² ≈ Δt Σ_n K_j(X_n) Θ(X_n) d. It uses the same design matrix.
- Eq. 25 is an optional drift correction for the diffusion.
- Drift and diffusion are solved **separately**. The paper solves each by least squares on the M kernel rows (LassoCV → OLS → STLSQ).
- No Itô formula or integration by parts is used for the diffusion. Only 1-d examples are shown: M = 50 centres on [−2.5, 2.5], h ≈ 2.2 × spacing.

**Difference from the naive design.** A naive design uses rows Σ_n [ψ_k(X_{n+1}) − ψ_k(X_n)] ≈ Δt Σ_n Lψ_k(X_n) with bump observables ψ_k, summed over all n. Those rows **telescope** to ψ_k(X_N) − ψ_k(X_0). For one long stationary trajectory they carry only the stationarity condition Σ_n Lψ(X_n) ≈ 0, a homogeneous equation.
- Least squares is pulled to c = 0.
- The overall scale of (b, Σ) is not identified.
- `results/weakform/phase1_degeneracy_double_well.md` shows this numerically: the zero model fits better than the truth, and LS has 112% coefficient error.

The paper's form is the same Itô identity, written with two kinds of test function:
- the **observable** is ψ = x_i (drift) or ψ = (x − X_n)_i (x − X_n)_l (diffusion);
- the **bump** K_j is a weight at the left point;
- E[(ψ(X_{n+1}) − ψ(X_n)) K_j(X_n)] = Δt E[Lψ(X_n) K_j(X_n)] + O(Δt²).

We follow the paper: drift and diffusion are separate regressions. Each column (drift component / diffusion pair) is fitted on its own, as in the strong form.

**Relation to the strong form.** Every strong estimator in `estimators.py` is "instrument × row": Zᵀ X v = Zᵀ y with Z = Θ(X_n). The weak form only changes the instrument to Z = K(X_n), the K bumps. The K × p system is then solved by least squares on the K rows, which is the paper's B ≈ A c.
- With Z = Θ(X_n), the weak code must reproduce the strong form exactly (identity check, Phase 1a).

## 2. Test functions

- **Gaussian bumps**, max value 1, on a tensor grid between the 1st and 99th percentile of each coordinate. Percentiles come from 3 pilot trajectories (ids 0, 1, 2) at the finest Δt.
- **Width** = grid spacing (default).
- **Fixed grid per system**, the same for every trajectory and Δt, so that rows can be pooled over trajectories.
- **Pruning:** bumps whose mean weight over the pilot data is below PRUNE × the largest are dropped (almost no data).

| system | grid | range | width | prune | K (rows) | unknowns per column |
|---|---|---|---|---|---|---|
| DW | 40 | [−1.710, 1.717] | 0.088 | 1e-3 | 40 | 15 |
| VdP | 15 × 15 | x1 [−3.22, 3.29], x2 [−2.84, 3.08] | 0.47, 0.42 | 1e-3 | 203 | 28 |
| Lorenz | 6 × 6 × 6 | 1–99% box | 6.2, 7.9, 6.8 | 1e-2 | 198 | 35 |

Deviations, and why:
- **Lorenz** uses 6³ instead of 8³. With 8³, 462 bumps survive pruning. The noise-covariance Grams cost ∝ K², and Lorenz would take ≈ 15 h. 198 rows for 35 unknowns is still comfortably over-determined.
- **Width.** The paper uses h ≈ 2.2 × spacing in 1-d. With that overlap the K × K row covariance becomes numerically singular, so it cannot be whitened. We therefore keep width = spacing, and run the paper's width as a DW sensitivity variant (`paperh`).
- **The main DW grid stops at ±1.71.** Data at |x| ≳ 2, where the noise is largest, get essentially zero weight. This is itself a down-weighting of the tails. A second DW variant (`wide`) puts 60 bumps on the 0.05–99.95% range so that the tails get full weight. This variant is part of the A-vs-B test.

## 3. Estimators (regressors at X_n; Δt-scaled targets as in the strong form)

| weak | strong | target y_n | regressor x_n | note |
|---|---|---|---|---|
| WF1 drift | FD1 | ΔX_n/Δt | Θ(X_n) | order 1 |
| WF2 drift | FD2 | (4ΔX_n − (X_{n+2} − X_n))/(2Δt) = [2(ψ_{n+1} − ψ_n) − ½(ψ_{n+2} − ψ_n)]/Δt, ψ = x | Θ(X_n) | Richardson, order 2 |
| WTr drift | Trap | ΔX_n/Δt | ½(Θ(X_n) + Θ(X_{n+1})) | IV: the instrument K(X_n) is independent of ΔW_n, so a regressor at X_{n+1} is allowed (exactly as in the strong Trap) |
| WF1 diff | FD1 | ΔX_iΔX_l/(2Δt) | Φ(X_n) | paper eq. 21–22 |
| WF2 diff | FD2 | (4 q1 − q2)/(4Δt), q2 = two-step products | Φ(X_n) | Richardson |
| WDS diff | DS | r_i r_l/(2Δt), r = ΔX − Δt b̂(X_n) | Φ(X_n) | same expectation as paper eq. 25 (Δt² b̂² subtracted) to O(Δt²(b − b̂)²) |
| WTr diff | Trap | s_i s_l/Δt, s = ΔX − ½Δt(b̂(X_n) + b̂(X_{n+1})) | Φ(X_n) + Φ(X_{n+1}) | IV as above |

- **Every strong estimator has a natural weak counterpart:** swap the instrument Θ(X_n) for K(X_n). None is left out.
- **Drift feeding WDS/WTr.** b̂ is the trajectory's own weak drift: WF1 for WDS, WTr for WTr, chosen by **weighted PASTIS**. This mirrors the strong form, where the trajectory's PASTIS FD1/Trap drift fed DS/Trap. Weighted PASTIS is used because plain row-OLS PASTIS picks k = 12 drift polynomials on weak rows.
- **WF2 and noise.** Per data point, WF2's target has 2.5× (drift) and 3× (diffusion) the noise variance of WF1. But a row sums smooth weights over consecutive n, and overlapping increments largely cancel. The row-noise covariance below accounts for this exactly: drift ≈ 1×, diffusion ≈ 1.5× WF1 per row.

## 4. Model selection on the weak rows

- **Path.** The same MIOSR best-subset path k = 0..12 per column as Oct 19 (Gurobi gap 0, timeout 60 s, warm starts). It is run on the p × p square-root problem of the K rows. The rows are column-equilibrated and QR-factorised: ‖B − A v‖² = ‖Qᵀ B − R v‖² + RSS_full.
- **PASTIS settings.** p = 0.001; n0 = whole library of the target (DW 15/15, VdP 56/84, Lorenz 105/210), as on Oct 19.

Four rules on the same path:
1. **PASTIS (plain, standard definition).** Every row has the same noise variance: s² = RSS_full/(K − p). I_k = −Q_k/(2s²), with Q_k = ‖B − A v_k‖² − RSS_full. k̂ = argmax I_k − k log(n0/p).
2. **PASTIS_h (our addition: "homoscedastic per data point").** This is the exact weak analogue of strong plain PASTIS, which assumes the same noise variance at every **data point**. Weak rows are sums, so even with constant per-point noise the row covariance is s_h² × C_h with C_h = Σ_n K_n K_nᵀ: rows in well-visited regions are far noisier than rows in rarely visited ones. Plain rule 1 ignores this.
   - W_k^h = min_{supp ⊆ S_k} (B − Av)ᵀ C_h⁻¹ (B − Av) / s_h².
   - s_h² = (full-library minimum of the same quadratic form)/(K − p).
   - k̂ = argmax −W_k^h/2 − k log(n0/p).
   - **Rule 2 is the A-vs-B test:** it has no data-dependent noise weighting at all.
3. **PASTIS_w (weighted; the analogue of robust PASTIS, no finite-difference pilot).**
   - Pilot: WF2 drift and diffusion by least squares on the rows, full library, no selection. a = 2Σ̂, with a_ii floored at 0.1 × its data mean and |a_il| ≤ √(a_ii a_ll).
   - Leading-order row covariance (Gaussian increments with covariance aΔt, conditional independence across n):
     - drift WF1/WTr: C = Σ_n K_n K_nᵀ a_ii(X_n)/Δt
     - drift WF2: C = Σ_n K̃_n K̃_nᵀ a_ii/Δt, with K̃_n = 1.5 K(X_n) − 0.5 K(X_{n−1})
     - diff WF1: C = Σ_n K_n K_nᵀ u^b/4
     - diff WF2: C = [Σ_n K³_n K³_nᵀ u^b + 2 Σ_n K_n K_nᵀ u^b]/16, with K³_n = 3K(X_n) − K(X_{n−1})
     - diff WDS: C = Σ K Kᵀ u/4
     - diff WTr: C = Σ K Kᵀ u
   - Here u = a_ii a_ll + a_il² and u^b = u + Δt(a_ii b_l² + a_ll b_i² + 2a_il b_i b_l). The drift mean of the squared increment is kept, with b from the pilot.
   - **Derivation for WF2.** Its row noise is Σ_n K_n(1.5ξ_n − 0.5ξ_{n+1}) = Σ_n ξ_n(1.5K_n − 0.5K_{n−1}), with ξ_n = σΔW_n/Δt. For diffusion, 4q1 − q2 = 3q1_n − q1_{n+1} − ζ_n, where ζ_n = cross product of consecutive increments (variance ≈ 2u Δt²). It is uncorrelated with the q1 noise.
   - **Computing C.** The K × K Grams Σ_n K Kᵀ w (and those for PASTIS_h) only set selection weights. They are computed on an evenly spaced subsample of at most 200,000 rows n per Δt and scaled by N/n_sub. X_{n−1} is taken with the same n, so the lag structure is exact. Rows and coefficients always use every data point. This keeps the run inside the time budget: with 10 workers the BLAS Grams ran at about 7 GF/s per process. The resulting relative error in C is about 1/√(points per bump), a few % for busy bumps, against a penalty of about 11 per term.
   - Rows are whitened with C (Cholesky; relative diagonal jitter 1e-12 … 1e-6 only if needed, recorded).
   - W_k = min_{supp ⊆ S_k} ‖L⁻¹(B − Av)‖² − (the same minimum over the full library). There is no free scale: C is absolute. k̂ = argmax −W_k/2 − k log(n0/p). Subtracting the full-library minimum changes no argmax; it only makes the exact early stop possible (W_k ≥ 0).
   - Calibration check: on a DW trajectory, W at the true model is 39 for 37 degrees of freedom.
4. **BIC.** The plain information with penalty (k/2) log N, where N = number of data points (as in the strong form).

Further conventions:
- **Coefficients** are the path coefficients (OLS on the rows, restricted to S_k) for every rule. The weights change only k, as for robust PASTIS on Oct 19.
- **Path extension.** If PASTIS_h or PASTIS_w picks k = kmax, the path is extended by 6. Plain PASTIS and BIC over-select massively on weak rows, so they are reported **censored at kmax = 12** and never trigger an extension (as AIC on Oct 19).
- **How far the path goes.**
  - DW (`stop = full`): k = 0..12 always, so all four rules are exact up to 12.
  - VdP and Lorenz (`stop = hw`): the path stops exactly once no larger k can win under PASTIS_h or PASTIS_w. Plain PASTIS and BIC are then **censored at the last computed k** (recorded as k_last). Their "% exact" is still exact, because censoring means k̂ ≥ k_last > k_true. "% missing" and the coefficient error of a censored fit refer to the k_last model.
  - Reason: MIOSR solves at k ≥ 7 cost about 10× those at k ≤ 6.
- **Scoring:** % exact / extra / missing and relative coefficient error per (estimator, Δt), with the same function as Oct 19 (`fit_sums.score`).

## 5. Data (same design as Oct 19)

- Same systems, true parameters, dictionaries (DW deg 14; VdP deg 6; Lorenz drift deg 4, diffusion sin-monomials deg 4), Δt grid and trajectory length.
- Trajectories are **regenerated** from the saved seeds; the identity check confirms the samples are bit-identical to the strong form's.
- **Resamples:** the same 100 single trajectories: perm = default_rng(0).permutation(1000)[:100], resample r = trajectory perm[r].
- **Pooled checks** (rows summed over trajectories, full-library and true-support least squares), two kinds:
  1. The 100 resample trajectories, from the fit runs. WDS/WTr there are fed the weak weighted-PASTIS drift.
  2. Rows-only runs over trajectories 0..N−1 (VdP 0–99, DW 0–999 if time allows). WDS/WTr there are fed the **strong** PASTIS FD1/Trap drift of the same trajectory, read from the Oct 19 sums (truth-free, and identical to what fed the strong DS/Trap).
  - A first gate run used the full-library LS drift instead. WTr diffusion blew up at Δt ≥ 0.015: the degree-14 LS drift is wild just outside the bump range, and b̂(X_{n+1}) is evaluated there. That run was discarded.
  - The strong side of each pooled check uses the saved Oct 19 sums of the same trajectories.
- **Saving:** one file per (trajectory, Δt) as soon as it is done, under `results/weakform/<variant>/<system>/`.

## 6. Expected run time (10 workers; single-run timings × ≈ 3 for contention)

The first launch, with exact full-data Grams and numpy kernel evaluation, measured 442 s per DW trajectory under load, about 5× the single-run time. It was stopped after 12 min and its files were deleted. The relaunch uses the row subsample for the Grams and a numba kernel evaluator. The evaluator gives bit-identical values about 10× faster.

| stage | per trajectory | total |
|---|---|---|
| DW fit, all 16 Δt (main, wide, paperh) | ≈ 2 min | ≈ 20–30 min per variant |
| VdP fit, all 20 Δt | ≈ 8–10 min | ≈ 1.5 h |
| Lorenz fit, all 20 Δt, 100 resamples | ≈ 20–30 min | ≈ 3–4 h |
| pooled rows (DW, VdP; up to 1000 trajectories) | DW ≈ 2 min, VdP ≈ 4 min | run last; partial pools are used if time runs out |
| Phase 3 (strong-form noise profile, DW) | — | minutes |
