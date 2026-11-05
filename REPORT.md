# Reproduction of Wanner & Mezić, arXiv:2306.17814v2 (Stochastic SINDy, higher-order estimates)

**Scale: the paper's full scale.** 1000 Euler–Maruyama trajectories per system, with the paper's step, T, Δt range, dictionaries and thresholds:
- **DW (double well):** h = 2e-4, T = 20000, 16 Δt in [0.002, 0.3].
- **VdP (Van der Pol) and Lorenz:** h = 2e-5, T = 1000, 20 Δt in [2e-4, 0.1].
- **Initial conditions:** N(0, I).

**Method.** Estimates are per trajectory, and the errors are exactly the Sec. 7 Err_m / Err_var. Paths are never stored: normal-equation sums are streamed per Δt, and a bit-identical second pass gives the drift-corrected diffusion sums. The 9 OU tests check exact expectations, the 1-vs-2 orders, and streaming equivalence.

**Runtime:** 203 min on a 10-core M4 (VdP 48, DW 42, Lorenz 113), plus a 2-min pilot. Details are in `02_full_reproduction.ipynb` and `results/*.csv`.

## Results (paper-faithful settings)
- **slope:** log-log slope of Err_m vs Δt in the given window, using only points above 3× the MC noise floor √(Err_var/1000).
- **Err_m:** at the smallest Δt. Paper values are read off its figures (±30%).

| system / target | methods | slope (window) | slope, all Δt | Err_m ours | Err_m paper |
|---|---|---|---|---|---|
| DW drift | FD1/FD2/Trap | 0.97/0.99/0.84 [0.01,0.1] | 0.87/0.64/0.61 | 9.8e-3/1.6e-2/1.5e-2 | 9e-3/5e-3/5e-3 |
| DW diffusion | FD1/DS/FD2/Trap | 1.02/1.08/1.73/1.45† [0.006,0.06] | 0.97/1.01/1.42/1.32 | 8.5e-3/6.0e-3/2.4e-3/1.9e-3 | 9e-3/6e-3/2e-3/1.5e-3 |
| VdP drift | FD1/FD2/Trap | 1.25/1.95/2.13 [0.01,0.1] | 0.88/0.49/0.25 | 6.5e-4/5.4e-4/5.4e-4 | 4.5e-4/3e-4/3e-4 |
| VdP diff., λ=0.02 | all | ≈0 | ≈0 | 0.175 (all) | 2.5e-3 … 1e-4 |
| VdP diff., λ=0.002* | FD1/DS/FD2/Trap | 1.13/1.17/1.62/1.71† [1e-3,1e-2] | 1.01/1.10/1.81/1.50 | 2.2e-3/1.8e-4/2.1e-5/1.7e-5 | 2.5e-3/4e-4/1.3e-4/1e-4 |
| Lorenz drift (deg 4) | FD1/FD2/Trap | 0.66/2.83/3.04 [0.004,0.04] | 0.76/1.40/1.05 | 5.1e-3/1.3e-3/1.1e-3 | 5e-3/7e-4/7e-4 |
| Lorenz diffusion | FD1/DS/FD2/Trap | 1.00/1.36/2.37/1.31† [1e-3,1e-2] | 0.99/1.43/2.20/1.64 | 0.33/1.2e-3/3.0e-4/2.0e-4 | >0.2/2e-3/1e-3/1e-3 |

\*λ/10 is our addition. †Only 3 points clear the noise floor.

## Matches
- **Order 1:** FD1 is order 1 throughout; diffusion slopes are 0.97–1.02. Drift-Sub is also order 1 with a smaller constant: about 30% below FD1 on DW (paper: 20–30%) and 10–300× below on VdP/Lorenz.
- **Order 2 where the bias is resolvable:** VdP drift (1.95 / 2.13), Lorenz diffusion FD2 (2.37) and Lorenz drift FD2/Trap (a steep ~2.8–3 onset above the plateau, as in Fig. 7.5).
- **Trapezoid diffusion** is the most accurate method in every system, but its order is unclear (1.3–1.7). The paper says the same.
- **Absolute levels** are within ~2× of the paper's figures. Ours are often lower for DS/FD2/Trap.
- **Variance:** drift Err_var is flat in Δt, diffusion Err_var falls with Δt, and both fall with T.

## Mismatches and likely reasons
1. **VdP diffusion at the PDF's λ = 0.02 cannot reproduce Fig. 7.4.** With the PDF's σ = ½ diag(1+0.3x₂, 0.5+0.2x₁), the true Σ coefficients 0.01125 and 0.005 are below λ. STLSQ deletes them, so Err_m = 0.175 for every method and Δt. At λ = 0.002 the paper's levels and ordering appear. The paper's σ, Σ convention or λ must differ from what is printed.
2. **DW drift: FD2/Trap (1.5e-2) do not beat FD1 (9.8e-3) at small Δt.** The paper shows ~5e-3.
   - All methods share a Δt-independent bias, about 6× the MC floor, on the same coefficients (x³ ≈ −0.01, x⁵ ≈ +0.006; z = 5–10).
   - It comes from finite T plus STLSQ selection: spurious x⁴–x⁷ terms pass λ = 0.005 in ~50% of trajectories, and the bias decreases with T.
   - FD1 looks better because its O(Δt) bias partly cancels this offset.
   - Numerics were ruled out: equilibrated cond ≈ 2e7, and normal equations match QR to 1e-9 with identical supports.
   - The paper's unspecified STLSQ details may explain its lower plateau.
3. **Second-order drift plateaus** sit above the MC floor: VdP 5.4e-4 vs 3.1e-4; Lorenz 1.1e-3 vs 3.1e-4. For VdP the debiased bias at Δt = 0.008 falls ∝ 1/T (1.3e-3 → 7.1e-4 → 3.9e-4 for T = 200 → 500 → 1000). That is the finite-T o(1) term the paper also cites.
4. **Lorenz FD1 drift** has a hump near Δt = 3e-3 from STLSQ support changes (overall slope 0.76; the paper's curve has a kink there too). Lorenz FD1 diffusion is ~1.6× the paper's value, with the same slope.
5. **Lorenz T ≤ 10 at Δt = 0.08** has fewer samples than unknowns (12 < 35). Our variance there is meaningless (up to 1e26); the paper likely used a minimum-norm solve.

## Setup choices and PDF inconsistencies (we followed the PDF)
- **DW Δt range:** Fig. 7.1 goes to ≈ 0.3, so we used [0.002, 0.3]. The PDF also supplies the Lorenz λ (0.05/0.02) and the N(0, I) initial conditions.
- **Lorenz drift dictionary:** the text says degree ≤ 4, but the listed terms reach degree 5. We ran both.
  - Degree 5 raises Err_var ~250× and floors Err_m at 8e-3, inconsistent with Fig. 7.5.
  - Degree 4 matches the paper's figures, so we use it.
- **Eq. (6.14)** lacks Θ₀* on the right-hand side, the Δt on Θα̃, and the ½. We used Θ₀*Θ₀β = (2Δt)⁻¹Θ₀*[(D₁−ΔtΘ₀α̃)ⁱ ⊙ (D₁−ΔtΘ₀α̃)ʲ].
- **Eq. (6.18)** lacks Θ₀* on the right-hand side.
- **Eq. (7.1)** writes dX_t for dt.
- **FD2 constant:** Table 7.1 gives 2C₁/3, but Thm 6.1 gives 1/3. Our OU test confirms 1/3 vs Trap's 1/12.
- **Fig. 7.2 caption** reads "0.04 = 4×10⁻³".

## Caveats
- **Slope windows** were chosen by inspection. Order 2 is visible over only ~1 decade before the noise and finite-T floors, as in the paper. The all-Δt slopes are floor-contaminated.
- **Err_m near the floor is not a bias measurement:** E[Err_m²] = bias² + Err_var/n.
- **Sec. 8 (measurement noise)** was not run.

---

# Addendum (Oct 13 2026): MIOSR instead of STLSQ

Diagnosis: STLSQ term selection causes most of the odd results above. These are VdP diffusion terms deleted by λ = 0.02 and spurious x⁴–x⁷ terms in the DW drift. This addendum replaces STLSQ with PySINDy's mixed-integer solver **MIOSR** (best subset under ‖v‖₀ ≤ k, solved exactly by Gurobi). All old STLSQ results are kept unchanged (`results/estimates/full/`, `results/*.csv`, `figures/`).

## Setup
- **Environment:** `.venv-miosr` (anaconda Python 3.13 plus system packages), pysindy 2.1.0, gurobipy 13.0.3.
- **License:** the **free pip license** (limit: 2000 variables and constraints) is enough. Our largest problem has 70 variables (Lorenz, 35 terms). No academic license is needed.
- **Solver setting:** MIOSR is used as-is, with one change: Gurobi's optimality gap is set to 0. MIOSR drops the constant yᵀy from its objective. The default 1e-4 *relative* gap can therefore be larger than the objective change from a weak true term (VdP's 0.005).
- **Check:** on DW sums, MIOSR's supports match exhaustive best-subset search for k = 1…4.
- **Ridge:** MIOSR's ridge term is set to α = 0. A ridge of only 1e-4 made Lorenz 100× faster but changed which terms were selected, so it is not used.

## How each estimator becomes an MIOSR problem
- **Same normal equations as before.** Every estimator is still the square system A v = b from the original code: A = Zᵀ X, b = Zᵀ y, with instruments Z = Θ₀ (or Φ₀).
- **Objective.** On a support S we minimize the generalized-IV (2SLS) objective Q(v) = (b − A v)ᵀ G⁻¹ (b − A v), where G = ZᵀZ.
- **FD1, FD2, Drift-Sub (A = G).** Here Q is exactly least squares, ‖y − Θ₀v‖² minus a constant.
- **Trapezoid.** Q is the standard instrumental-variables objective. On the full support it reproduces the original estimator.
- **How MIOSR sees it.** With G = LLᵀ, Q = ‖L⁻¹b − L⁻¹A v‖². So MIOSR gets a p×p "square-root" problem built only from the Gram sums.
- **After selection,** the coefficients are the exact minimizer of Q on the chosen support (a polished least-squares or IV refit).
- **Column by column.** Each drift component and each diffusion pair (i ≥ j) is selected separately, with its own k.

## Choosing k (the true terms are never used)
**Blocked 5-fold cross-validation with the one-standard-error rule. No information criterion.**
1. **Folds.** Each trajectory's sums are kept separately for 5 contiguous time blocks. For fold f, the best k-term model is fitted on the other 4 blocks and scored on block f by Q_f(v). For the least-squares estimators this is the held-out squared prediction error, up to a constant that does not depend on k.
2. **Sweep.** k runs 1, 2, …. It stops after 2 values of k in a row that do not improve the mean CV loss, or at k = 10.
3. **Pick.** k̂ is the smallest k whose mean CV loss is within one standard error of the best k. The SE comes from the per-fold *differences* L_f(k) − L_f(k_best). This pairing removes the large fold-to-fold scatter of the constant.
4. **Final fit.** MIOSR with k̂ on all 5 blocks.

**Why not AIC/BIC.** An information criterion needs a noise variance, and here the noise does not fit a single-variance model:
- it is heteroscedastic (DW σ(x) = 1 + x²/4; high monomials weight the tails, where the noise is largest);
- it is serially correlated for FD2 (overlapping increments);
- for the trapezoid, the regressor is correlated with the noise. That is why it needs instruments.

A single σ̂² from these Gram sums would be miscalibrated by an unknown, column-dependent factor. Held-out loss on separate time blocks measures out-of-sample error directly, with none of these assumptions. Plain CV tends to add spurious terms (it acts like AIC, roughly 16% per null term). The one-SE rule offsets that. Blocks are 4000 time units (DW) or 200 (VdP/Lorenz) long, far beyond the correlation times. The few scalar target moments needed for a BIC variant are also saved, so it can be tried later without new simulation.

**Small leak.** Drift-Sub and trapezoid diffusion use the drift estimate of the whole trajectory, including the held-out block. This is the paper's own construction. It affects only those two diffusion estimators' CV.

**Empty model allowed.** The sweep starts at k = 0. Some diffusion pairs, such as VdP's off-diagonal Σ₁₂, have no true terms. The first version started at k = 1, so it forced one spurious term into every such pair. The 3-trajectory VdP test showed this, and it was fixed before the results below.

## Small test
Paper's h and T, 5 CV blocks per trajectory, MIOSR with k from CV. STLSQ is fitted on the *same* sums with the paper's thresholds. These STLSQ fits reproduce the old estimates to 1e-13, with identical supports.

"Exact" = % of trajectories whose selected terms are exactly the true ones. "Small Δt" = DW Δt ≤ 0.008, OU ≤ 0.02, VdP ≤ 0.002.

| test | target / methods | MIOSR exact, small Δt | STLSQ exact, small Δt | median coef. error, small Δt (MIOSR / STLSQ) |
|---|---|---|---|---|
| DW, 10 traj, T = 20000 | drift FD1 / FD2 / Trap | 96 / 92 / 100% | 12 / 20 / 12% | 1.4–3.8% / 3.4–3.9% |
| DW | diffusion FD1 / FD2 / DS / Trap | 66 / 86 / 88 / 88% | 22 / 20 / 42 / 46% | 0.5–3.6% / 0.7–2.4% |
| OU (dX = −X dt + 0.5 dB), 10 traj, T = 1000, dictionary 1…x⁶ | drift | 83–87% | 3–7%* | 2.7–3.4% / 57–74%* |
| OU | diffusion FD2 / Trap | 97 / 100% | 50 / 60%* | ≤ 0.8% / 1–9%* |
| VdP, 3 traj, T = 1000 | diffusion FD2 / Trap | 75 / 75% | 0% (λ = 0.02 deletes 0.01125, 0.005) | 0.2–0.3% / 18% |
| VdP | drift FD1 / FD2 / Trap | 71 / 100 / 88% | 100% | ≈ 0.9% / ≈ 0.9% |
| Lorenz, **1 traj only**, Δt ≤ 0.002 | drift FD1 / FD2 / Trap | 38 / 100 / 100% | 100 / 62 / 88% | 0.2–0.4% / 0.2–0.8% |
| Lorenz | diffusion FD2 / Trap | 62 / 50% | 12 / 12% | 0.6–0.8% / 1.9–4.7% |

\*The OU STLSQ thresholds (0.05 / 0.01) are our own choice: the paper has no OU example. That comparison is only indicative.

Findings:
- **The STLSQ diagnosis holds for DW and VdP diffusion.**
  - With MIOSR, DW drift FD2/Trap no longer carry spurious x⁴–x⁷ terms at small Δt. Their coefficient error drops to about 1.4%, below FD1, as the paper predicts.
  - VdP diffusion keeps its small true terms.
- **At coarse Δt MIOSR + CV picks extra terms.** This is not a selection failure. The finite-Δt *population* estimate really has those terms. For example, the OU FD1 diffusion estimate has an x² coefficient (1 − e^{−Δt})²/(2Δt), already checked in `tests/test_ou.py`. So "exact-term rate vs Δt" is a direct picture of each estimator's bias.
  - DW drift FD1 loses exactness above Δt ≈ 0.008.
  - FD2 holds up to 0.03, and Trap up to about 0.04.
  - This is the order-1 vs order-2 difference again.
- **Negative results.**
  - On VdP drift, STLSQ (λ = 0.05) was already perfect. MIOSR + CV adds an extra term in 0–29% of trajectories at small Δt, with no change in coefficient error.
  - CV with the one-SE rule still slightly over-selects when the data are very informative.

**Time per regression** (one estimator, one Δt, all columns, incl. 5-fold CV and the k sweep). Measured with 10 parallel workers on the 10-core M4:

| system | terms | ms per MIOSR solve | s per regression | fit time per trajectory (all 7 estimators × all Δt) |
|---|---|---|---|---|
| OU | 7 | 8 | 0.15 | 13 s |
| DW | 15 | 20 | 0.54 | 61 s |
| VdP | 28 | 50 | 3.5 | 490 s |
| Lorenz | 35 | 102 | 13.4 | 1875 s (1 core) |

MIOSR solve time grows quickly once k passes the true number of terms, for example on Lorenz drift: k = 5: 0.3 s, k = 7: 2.4 s, k = 8: 5.5 s.

## Data saved for later refits
- **Stage 1, `run_sums.py`.** Simulates exactly as before (same seeds, kernels, Δt grid, two passes) but saves **sums, not paths or coefficients**: `results/sums/<tag>/<system>/traj_XXXX.npz`. For each Δt and each of the 5 time blocks it stores:
  - Gram matrices Θ₀ᵀΘ₀ (packed), Θ₀ᵀΘ₁, Φ₀ᵀΦ₀, Φ₀ᵀΦ₁;
  - targets Θ₀ᵀD₁, Θ₀ᵀD₂, Φ₀ᵀ(D₁ⁱD₁ʲ), Φ₀ᵀ(D₂ⁱD₂ʲ);
  - the drift-corrected diffusion targets (Drift-Sub, trapezoid), for both the STLSQ drift and the MIOSR drift;
  - a few scalar target moments (for a possible BIC);
  - the drift coefficients used.
- **Size:** DW 0.24 MB, VdP 1.2 MB, Lorenz 3.4 MB per trajectory, so **about 4.8 GB for 1000 trajectories of all three** (disk had 8.1 GB free).
- **Stage 2, `fit_sums.py`.** Fits MIOSR (and STLSQ) from the sums and scores them; no simulation.
  - A *resample* sums the blocks of `--pool` trajectories drawn without replacement. `--pool 1` means one trajectory per resample, which is the paper's per-trajectory setting.
  - `--n-resamples 100` gives 100 resamples. A different seed draws a different 100.
  - Output: per-resample coefficients, k̂, and support/error scores (`results/miosr/*_scores.csv`).
- **`plot_miosr.py`** draws:
  - (a) for each estimator and Δt, the % of resamples with exactly the true terms, with ≥ 1 extra term, and with ≥ 1 missing term;
  - (b) the relative **coefficient** error ‖ĉ − c‖/‖c‖ (median and IQR), with MIOSR solid and STLSQ dashed.
  - Test-scale figures: `figures/miosr/test_*`.
- **Limitation.** The Drift-Sub/trapezoid diffusion sums are tied to the drift fitted on that trajectory. Pooled resamples (`--pool > 1`) reuse each trajectory's own drift, which is an approximation. Making those sums drift-independent would need third-order tensors, about 8 MB per trajectory per pass for VdP/Lorenz, which is too big.

## The third subplot of the old Lorenz figure, and the 1e26
- **What it shows.** The right panel of `figures/lorenz_drift_deg4.png` (and the other Lorenz figures) is the paper's third panel: **Err_var, the trajectory-to-trajectory variance of the drift coefficients, vs trajectory length T** at fixed Δt = 0.08 (diffusion: Δt = 0.02), for T = 1, 2, 5, …, 1000. It should fall like 1/T, shown by the dashed guide.
- **Why 1e26.** At T = 1 and Δt = 0.08, one trajectory has only **11 regression rows for 35 unknowns per component** (degree-4 monomials in 3 variables). At T = 2 it has 24, still too few. Θ₀ᵀΘ₀ is then singular.
  - `np.linalg.solve` does not always raise an error on a numerically singular matrix. In **trajectory #252** it returned FD2 coefficients of about **2×10¹⁶** (60 non-zeros) instead of failing.
  - Err_var averages squared deviations over the 1000 trajectories and divides by ‖c_true‖² ≈ 1000. So that single trajectory gives (2×10¹⁶)²/1000/1000 ≈ 10²⁷. The csv has 1.2×10²⁷ for FD2 at T = 1.
  - The other T ≤ 10 points (10⁴–10¹¹) come from the same rank-deficient or ill-conditioned systems. Only from T ≈ 20 on (≥ 250 rows) does the panel measure real sampling variance.
- **What should have been done.** Skip or mask fits with fewer rows than unknowns, or use a minimum-norm solve. Either way the T ≤ 10 points are meaningless and should not be plotted. The MIOSR rerun drops the T-scan.

## Full-scale rerun: cost estimate. DW and VdP were run; Lorenz was not
Measured per-trajectory costs, scaled to 10 workers on the 10-core M4:

| system | stage 1: simulate + save sums (incl. MIOSR drift for Drift-Sub/Trap), 1000 traj | stage 2: MIOSR fits, 100 resamples | stage 2 for all 1000 traj |
|---|---|---|---|
| DW | 34 s/traj → **≈ 1.0 h** | 61 s → 0.2 h | 1.7 h |
| VdP | ≈ 75 s/traj → **≈ 2.1 h** | 490 s → 1.4 h | 14 h |
| Lorenz | 1111 s/traj (1075 s of it MIOSR+CV drift) → **≈ 31 h** | 1875 s → 5.2 h | 52 h |
| **total** | **≈ 34 h** | **≈ 7 h** | — |

**Total ≈ 40 h, so the full Lorenz run was not started at this stage.**
- **Lorenz is the bottleneck.** It has 35 terms × 20 Δt × 33 regression columns, each with a 5-fold CV k sweep. Exact MIOSR proofs get slow once k passes the true support.
- **Disk:** the full sums take about 4.8 GB.

**Why Lorenz now needs ~31 h when the old run did all three systems in 3.5 h.** The simulation did not get slower. The time goes into exact model selection *inside* the run:
- **Old run:** 113 min for 1000 Lorenz trajectories on 10 workers, about 68 s per trajectory. STLSQ solves a 35×35 linear system a few times per column, in milliseconds.
- **New run:** 1111 s per trajectory. Of this, **1075 s is MIOSR + CV** and only **about 36 s is simulation and saving sums** (no faster or slower than before).
- **Why MIOSR is needed mid-run.** The Drift-Sub and trapezoid diffusion sums use residuals D₁ − Δt Θα. So the MIOSR drift α (FD1 and Trap) must be chosen before pass 2 can run. That means 20 Δt × 2 methods × 3 components = 120 columns.
  - Each column needs 5 CV folds × a k sweep (0 … k̂+2), about 2000 MIOSR solves per trajectory.
  - Each solve is a mixed-integer program that Gurobi solves *to proven optimality*. With 35 strongly correlated monomials, proofs take 0.1–5 s once k passes the true support (k = 5: 0.3 s, k = 8: 5.5 s).
- **Size compared with the other systems.** DW (15 terms, 32 columns) needs about 10 s of this per trajectory, and VdP (28 terms, 80 columns) about 40–85 s. So only Lorenz blows up.
- **Ways to remove most of it** (not done):
  - option 2 below, which runs this step only for the 100 resampled trajectories;
  - fewer folds, or BIC instead of CV;
  - a time limit per solve, which accepts an unproven but usually optimal subset.

Options, all without using the true terms:
1. **DW + VdP now at full scale:** about 3 h for stage 1 plus 1.6 h for fits.
2. **Lorenz, run MIOSR drift + pass 2 only for the 100 trajectories that will be resampled.** The other 900 get pass-1 sums only, which is cheap. Lorenz then takes about 4 h, plus 5 h of fits.
3. **Make Lorenz CV cheaper:** 3 folds instead of 5 (~40% less), or BIC instead of CV (~6× less; the needed moments are already saved).

## Full-scale results: double well and Van der Pol (run Oct 13)
1000 trajectories per system, sums saved. Then 100 resamples of one trajectory each (drawn with replacement from the 1000), refit by MIOSR + CV and by STLSQ (the paper's thresholds) from the *same* sums. True terms are used only for scoring. Lorenz was not run.

Figures (solid = MIOSR + CV, dashed = STLSQ):
- (a) term selection: `figures/miosr/full_double_well_selection_{drift,diff}.png`, `figures/miosr/full_vdp_selection_{drift,diff}.png`. Rows: % of resamples with exactly the true terms / ≥ 1 extra / ≥ 1 missing.
- (b) coefficient error ‖ĉ − c‖/‖c‖ (median, MIOSR 25–75% band): `figures/miosr/full_{double_well,vdp}_coef_error.png`.
- Numbers: `results/miosr/full_*_fit_summary.txt`, per resample `full_*_pool1_scores.csv`, rates `full_*_pool1_rates.csv`.

**Run time.** Total 8 h 55 min, about twice the 5.0 h estimate.

| step | estimate | actual |
|---|---|---|
| DW sums, 1000 traj | 1.0 h | 1.5 h (88 min) |
| VdP sums, 1000 traj | 2.1 h | 5.0 h (297 min) |
| DW fits, 100 resamples | 0.2 h | 0.17 h (0.49 s per regression incl. CV; 18 ms per MIOSR solve) |
| VdP fits, 100 resamples | 1.4 h | 2.3 h (5.6 s per regression incl. CV; 81 ms per solve) |

The estimate came from short tests with few workers. With 10 workers on 10 cores, each Gurobi solve ran 2–3× slower (likely shared caches and memory bandwidth, and some workers landing on the slower efficiency cores; not measured), and VdP's MIOSR drift time per trajectory varied a lot (60–750 s). No solve hit its 10 s limit (0 of 1.27 million), so every selected subset is a proven best subset.

### Double well
| fine Δt (0.002–0.01), % exactly right | MIOSR + CV | STLSQ |
|---|---|---|
| drift FD1 / FD2 / Trap | 86–93 / 90–95 / 92–98 | 6–15 / 7–11 / 5–15 |
| diffusion FD1 / FD2 / Drift-Sub / Trap | 32–89 / 66–88 / 77–87 / 84–92 | 8–47 / 10–43 / 27–68 / 23–63 |

- **STLSQ's problem is extra terms.** It keeps ≥ 1 wrong term in 85–95% of drift fits even at fine Δt. MIOSR keeps one in 2–14%.
- **That shows in the drift coefficients.** At Δt = 0.002, the error is 1.4% (MIOSR FD2/Trap) vs 4.0–4.4% (STLSQ). At coarse Δt both are equal, because estimator bias dominates there, not selection.
- **The diffusion "missing" spikes at middle Δt are real, not a solver failure.** The true diffusion is (1 + x²/4)² = 1 + x²/2 + x⁴/16. The term dropped is always x⁴ (coefficient 0.0625). As Δt grows, each estimator's bias moves the fitted x⁴ coefficient through zero and flips its sign. The Drift-Sub median goes from +0.06 to −0.01 near Δt = 0.06. The trapezoidal one goes +0.027 → 0 → −0.033 between Δt = 0.02 and 0.15. Near the crossing, the best model really has no x⁴, so CV drops it. As a result, "exact" at coarse Δt is partly luck: the coefficient errors there are 15–70%.
- **With MIOSR, the paper's order holds for diffusion selection:** Trap ≥ Drift-Sub ≥ FD2 > FD1. Trap stays ≥ 72% exact up to Δt = 0.04.

### Van der Pol
| fine Δt (2e-4–2e-3), % exactly right | MIOSR + CV | STLSQ |
|---|---|---|
| drift FD1 / FD2 / Trap | 82–86 / 85–88 / 83–87 | 99–100 (all three) |
| diffusion FD1 / FD2 / Drift-Sub / Trap | 0 / 73–84 / 46–76 / 73–81 | 0 (all four) |

- **Diffusion: MIOSR fixes STLSQ's failure.** STLSQ misses a true diffusion term in 100% of resamples at every Δt. Its thresholds cut the small x₁, x₂ terms, which leaves a flat 17.5% error. MIOSR's error is 0.13% (Trap/Drift-Sub) to 0.15% (FD2) at Δt = 2e-4, which is 100× better. It stays below 1% for Trap up to Δt = 0.01.
- **Drift: STLSQ is better at selection, and the cost of MIOSR is small.** MIOSR adds an extra term in 12–18% of resamples. The extra term is a different, weak monomial each time (no single term is picked in > 4% of fits). That is CV noise from the one-standard-error rule with 5 folds, not bias. The coefficient error is nearly the same: 0.85% vs 0.81%.
- **FD1 diffusion is never exact with MIOSR, even at Δt = 2e-4.** This is the estimator's own O(Δt) bias, not a selection error. FD1 contains roughly ½ Δt · α(x)², and for x₂ that includes monomials such as x₁⁴x₂² and x₁³x₂. They are inside the degree-6 dictionary. With T = 1000 the data detect them, so CV keeps them, with coefficients of about 1e-4. The FD1 error (0.3% at 2e-4, rising linearly with Δt) is still 60× smaller than STLSQ's.
- **Coarse Δt.** FD1 and FD2 drift pick up extra terms above Δt ≈ 0.01 and ≈ 0.05. Trap drift stays at 76–88% exact over the whole grid.

### Summary
- **The odd STLSQ results were mostly selection artifacts.**
  - Double well: STLSQ almost always keeps extra terms.
  - Van der Pol diffusion: STLSQ always drops true terms.
  - With MIOSR + CV, the estimators separate as the paper says. Trapezoidal is best, then Drift-Sub and FD2, and FD1 is worst. The higher-order estimators keep the true terms to larger Δt.
- **MIOSR is not free.**
  - About 2–18% of fine-Δt fits (depending on system and estimator) get a spurious weak term from CV noise.
  - It is about 10–100× slower than STLSQ: 0.5 s (DW) and 5.6 s (VdP) per regression including CV.
  - At coarse Δt, MIOSR faithfully selects the *biased* model, so exact-support rates there measure estimator bias, not selection quality.

# Addendum (Oct 19 2026) PASTIS: choosing k by an information criterion instead of CV

Notebook: `04_pastis_results.ipynb` (built by `make_notebook_04.py`). Driver: `run_pastis_all.sh`, log `results/pastis_run.log`.
New outputs only: `results/sums/pastis/`, `results/pastis/`, `figures/pastis/`. Nothing from Oct 13 was overwritten. STLSQ is not in any new figure.

## Method
- **Path.** For each regression column (drift component b_i, or diffusion pair Σ_ij) and each estimator/Δt, MIOSR (Gurobi, gap 0, 60 s limit) gives the best subset of every size k = 0..12, minimising the same objective Q(v) = (b − Av)ᵀG⁻¹(b − Av) as on Oct 13. The path is warm-started. If a rule picks k = 12, it is extended by +6, resuming from where it stopped (DW 543 extensions, VdP 1090; listed in the log).
- **Noise and information.** s² = (Σy² − bᵀG⁻¹b)/(N − n_lib), with Σy² rebuilt from the saved moments. I_k = −Q_k/(2s²).
- **PASTIS** (Gerardos & Ronceray, PRL 135, 167401): k̂ = argmax I_k − k·log(n0/p), p = 0.001, n0 = the whole library of the target (DW 15/15, VdP 56/84, Lorenz 105/210 for drift/diffusion).
- **Also reported:** PASTIS with p = 0.01; per-column n0; AIC (penalty k); BIC ((k/2) log N); the Oct 13 CV; and the thesis rules (below).
- **Drift for the Drift-Sub/Trap diffusion sums.** The re-simulation (same seeds, 1000 trajectories per system) uses the PASTIS drift. Then 100 resamples of one trajectory each (pool = 1, seed 0), the same ones as Oct 13.

**Caveats**
- PASTIS is derived for drift with Gaussian increments. Using it on diffusion columns is our extension.
- FD2 rows overlap (each increment appears in two rows), so its rows are correlated. Its s² and I_k are then only approximate.
- For Trap (an IV/2SLS problem), Q is the IV objective and s² is a proxy for the noise level, not a true residual variance.

## Robust PASTIS (our addition)
Plain PASTIS assumes each superfluous term gains about χ²₁/2 ≈ 0.5 in information. DW diffusion noise has variance ∝ (1 + x²/4)⁴, and the degree-14 dictionary is very tail-heavy. A random high-degree term there gains 10–200, so PASTIS keeps 5–10 of them.

Robust PASTIS fixes this:
- Same path, same coefficients. Only the score changes.
- Score: W_k = min over the best support of (b − Av)ᵀH⁻¹(b − Av). This is the efficient-GMM (sandwich) statistic, with H = Σ Var(y|x) z zᵀ. k̂ = argmax −W_k/2 − k·log(n0/p).
- H is accumulated during simulation from a pilot noise shape (no truth used): FD2 diffusion, plain LS on the terms of degree ≤ half the maximum degree. a_ii is floored at 0.1 × its mean, and a_ij is clipped so each 2×2 block is PSD. For FD1/FD2 diffusion the pilot also includes the drift term.
- H is rescaled so that its overall level matches s².
- If H = s²G, then W = Q/s² and robust PASTIS equals PASTIS (unit-tested).

## Results, double well (100 resamples; % with exactly the true terms, averaged over Δt ≤ 0.01)
| | CV (Oct 13) | PASTIS | robust PASTIS | BIC |
|---|---|---|---|---|
| drift FD1 / FD2 / Trap | 90 / 92 / 96 | 75 / 91 / 78 | 100 / 99 / 100 | 59 / 85 / 64 |
| diffusion FD1 / FD2 / Drift-Sub / Trap | 64 / 77 / 82 / 89 | 0 / 4 / 1 / 2 | 74 / 86 / 98 / 95 | 0 / 3 / 0 / 0 |

- **Plain PASTIS fails on DW diffusion** (heteroscedasticity, above).
  - Its median coefficient error is 2.0–6.4% vs 0.6–4.4% for CV.
  - The extra terms are high powers with tiny coefficients (x¹⁰–x¹⁴).
- **Robust PASTIS is as good as or better than CV** in every row.
  - Coefficient errors are the same as CV's (Trap diffusion 0.60%, FD2 0.85%, drift 1.4–4.0%).
- **Coarse Δt** (> 0.01): every rule picks the *biased* model. The FD1 drift x⁵ term, for instance, is kept 54–100% of the time, so the exact rates there measure estimator bias, not selection quality (as on Oct 13).

## Results, Van der Pol
| % exact, Δt ≤ 0.01 | CV | PASTIS | robust PASTIS | BIC |
|---|---|---|---|---|
| drift FD1 / FD2 / Trap | 83 / 86 / 86 | 94 / 100 / 95 | 95 / 100 / 100 | 80 / 100 / 85 |
| diffusion FD1 / FD2 / Drift-Sub / Trap | 0 / 72 / 48 / 78 | 0 / 87 / 27 / 56 | 0 / 100 / 78 / 100 | 0 / 65 / 12 / 26 |

- **On VdP drift, PASTIS beats CV.** It removes most of the spurious weak terms that CV's one-SE rule let in.
- **VdP diffusion: robust PASTIS is the best rule.**
  - FD2 and Trap are 100% exact at fine Δt.
  - Plain PASTIS still over-selects mildly (Trap 56%).
- **Coarse Δt.** Trap drift is 95% exact under PASTIS vs 84% under CV. Trap diffusion is 47% under PASTIS vs 63% under CV.
- **Coefficient errors** at fine Δt are the same for all three rules (0.4–0.9%, FD1 diffusion 4.1–4.2%).

## Does FD1 still pick extra diffusion terms under PASTIS? Yes, and they are the predicted O(Δt) bias, not selection noise
- **The FD1 bias formula.** E[ΔxΔxᵀ/Δt | x] = Σ + Δt[½bbᵀ + ¼((∇b)a + a(∇b)ᵀ + La)] + O(Δt²), where La is the generator applied to a. The drift analogue is b + (Δt/2)Lb.
  - This comes from the generator expansion (`src/theory.py`) and is checked symbolically for all three systems.
- **VdP Σ21.** At Δt = 0.006, PASTIS keeps x2², x1x2 and x1²x2² in 97–99% of fits; robust PASTIS keeps them in 100%.

  | term | predicted | pooled LS (1000 traj) | PASTIS mean coef |
  |---|---|---|---|
  | x2² | +0.00297 | +0.00296 ± 0.00003 | +0.00283 |
  | x1x2 | −0.00375 | −0.00371 ± 0.00007 | −0.00379 |
  | x1²x2² | −0.00300 | −0.00307 ± 0.00006 | −0.00313 |

  Σ22's extra terms (x2², x1³x2, x1²x2², x1⁴x2², x1x2) match their predictions just as closely, within 1–4%.
- **VdP Σ11** has no first-order bias in the dictionary.
  - Robust PASTIS gets it 100% exact for Δt ≤ 0.02.
  - Plain PASTIS gets 54–68%; CV gets 88–92%.
- **So "FD1 0% exact" is correct behaviour.** The estimator's target really contains these terms, and any rule that detects them is right to keep them. Figures: `figures/pastis/*_fd1_bias_{diff,drift}.png`. Table: `results/pastis/fd1_bias.md`.
- **DW drift x⁵ (FD1).** It matches the first-order prediction up to Δt ≈ 0.15.
- **DW diffusion x⁶.**
  - Predicted: +0.0021 (1st order) / +0.0023 (2nd).
  - Pooled LS: +0.0028 ± 0.001.
  - The other extra DW terms (x⁸–x¹⁴) have predicted coefficient 0 and pooled coefficient ≈ 0. They are noise picked up by plain PASTIS, and robust PASTIS drops them.
- **Side finding: single-trajectory LS on the degree-14 DW dictionary is itself biased in finite samples.**
  - The mean of the 1-trajectory fits differs from the pooled fit (x⁶: 0.0127 vs 0.0028; x¹⁰: 7.7e-4 vs 2.5e-5).
  - The pooled fit over all 1000 trajectories is what matches theory.

## Gurevich (2025) dissertation, Sec. 4.1: rules for choosing k, all computed from the path
SPIDER solves a homogeneous problem (Gc = 0, weak form) and picks k from the best-k residuals r_k. We used r_k = sqrt(RSS_full + Q_k).
1. **Residual ratio (DG_ratio):** the smallest k with r_k/r_1 < ε.
   - No ε is given in the thesis; we used 0.1.
   - DW and VdP: r_k is noise-dominated, so r_k/r_1 ≈ 1 and the rule never triggers (always k = kmax, 0% exact).
   - Lorenz (shortened path): it works only for FD2 (85% exact at Δt ≤ 0.002) and keeps extra terms everywhere else.
2. **Residual jump (DG_jump):** the largest k with r_{k−1}/r_k > γ.
   - γ = 1.5, the value from the thesis's Ch. 5.
   - A true term lowers r_k by far less than ×1.5 here, so the rule always picks k = 0.
3. **AIC / BIC with an RSS likelihood (DG_AIC / DG_BIC):** N log(RSS_k/N) + 2k or + k log N. For large N these are the same as our AIC/BIC, and the results agree exactly in every table row.
- The thesis notes that AIC is the jump rule with γ = e^{1/N}, so a larger γ means sparser models. PASTIS's log(n0/p) penalty does the same thing with a calibrated false-positive rate.
- Both residual rules are built for noise-free weak-form relations, where r_k drops to about 0 at the true support. They do not carry over to noisy increment regressions. The likelihood rules do carry over, but AIC/BIC penalties are too weak for 15–210-term libraries: AIC 0–21% exact.

## Timing (CPU seconds per resample, all estimators × Δt)
| | CV (Oct 13) | full path k = 0..12, all rules | PASTIS only (exact early stop) |
|---|---|---|---|
| double well | 54.8 s (3020 solves) | 47.2 s (1360) | 17.6 s (662) |
| Van der Pol | 780 s (9640) | 3230 s (4390) | 185 s (1600) |

- PASTIS alone is **3× (DW) to 4× (VdP) cheaper than CV**.
  - It stops the path as soon as a larger k can no longer win, using Q_k ≥ 0.
  - It also needs no folds.
- The full path to k = 12 is expensive for VdP. Large-k best-subset problems on the 84-term diffusion library cost ~0.7 s per solve on average, and 48 of 438,540 solves hit the 60 s limit.
- Run wall times:
  - DW sums: 130 min.
  - VdP sums: 3.6 h.
  - DW fit: 8 min.
  - VdP fit: 9.1 h with 10 workers.
- Full table: `results/pastis/timing.md`.

## Lorenz (first full Lorenz run; no CV comparison exists)
1000 trajectories, re-simulated with the Oct 13 seeds. Then 100 resamples, path with the exact early stop (Decision 3).
- Sums: 14.3 h for 1000 trajectories (ETA from the 5-trajectory timing was 12.2 h). Fit: 3.2 h.
- 7 of 330,123 solves hit the 60 s limit; 2364 path extensions.

| % exact | Δt ≤ 0.002 | Δt ≤ 0.01 |
|---|---|---|
| **PASTIS** drift FD1 / FD2 / Trap | 32 / 100 / 100 | 20 / 92 / 100 |
| **PASTIS** diffusion FD1 / FD2 / Drift-Sub / Trap | 0 / 100 / 41 / 100 | 0 / 75 / 25 / 99 |
| **robust PASTIS** diffusion FD1 / FD2 / Drift-Sub / Trap | 0 / 100 / 54 / 100 | 0 / 73 / 33 / 99 |
| **BIC** drift / diffusion Trap | 100 / 88 | 96 / 87 |

- **Trap is the clear winner.** Under PASTIS it is 99–100% exact for drift and diffusion up to Δt = 0.01, with median coefficient errors of 0.10% (drift) and 0.44% (diffusion) at Δt ≤ 0.002.
- **Plain and robust PASTIS agree** on Lorenz, except Drift-Sub diffusion (41 vs 54%). The plain version works here, probably because the Lorenz diffusion dictionary uses bounded sin terms instead of the tail-heavy DW powers (not tested).
- **Coarse Δt (> 0.01):** almost nothing is exact (Trap diffusion 24%). The Lorenz drift is large, so every estimator's bias grows fast with Δt.
- **FD1 is never exact, even at Δt = 2e-4.** The reason is the same as for VdP: its O(Δt) bias is large because the drift is large.
  - Σ21 gets a constant ½Δt·b1b2 + …: predicted +5.12 at Δt = 0.006, pooled LS +5.16 ± 0.008, PASTIS mean +5.16, selected 100%.
  - The sin·sin terms in Σ31 and Σ32 match within 2–4%.
  - FD1 drift's extra x1x3, x2x3, x1²x2, x2², x1², x1²x3 terms match their predictions within ~10%.
  - A few diffusion terms match less well (Σ11 sin²x1·sin²x2: 0.11 predicted vs 0.31 pooled; Σ33 sin x1·sin x2: 0.73 vs 1.38). On the sin dictionary the prediction is only an LS projection, and higher-order terms project onto these. Not investigated further.
- **AIC** is 0–5% exact except FD2 (88–95%). **DG_jump** is always k = 0. On this shortened path, AIC and BIC are lower bounds on k̂.

Timing (CPU per resample): 1136 s for the path with all rules, 716 s for PASTIS only. CV was never run for Lorenz. At the Oct 13 VdP ratio (CV ≈ 4× PASTIS), it would have cost about 50 min per resample.

## Design decisions
1. **Per-column fits.** Each column (drift component or diffusion pair) is fitted separately, with its own s², which is the same as a diagonal D̄ in the paper. The penalty is per term, so maximising the summed criterion is the same as maximising each column. n0 = the whole library of the target.
2. **Trap.** I_k = −Q_k/(2s²), with Q_k the IV objective.
3. **Lorenz fits use an exact early stop** (`--stop ic`). The path goes only as far as a larger k could still win under PASTIS (both p values, per-column n0) or robust PASTIS.
   - So those rules are exact. AIC, BIC and the thesis rules are evaluated on the shortened path and are lower bounds.
   - BIC is excluded from the stop because its weak penalty forces long paths. The full 0..12 Lorenz path would cost about 60 h of fitting.
   - DW and VdP use the full path.
4. **Stage-1 drift** (the one feeding Drift-Sub/Trap diffusion) uses the PASTIS early stop. It gives the same k̂ as the full path (tested).
5. **kmax extension.** When PASTIS (any variant), BIC or robust PASTIS picks k = kmax, the path is resumed with kmax + 6, repeatedly. AIC hitting kmax does not trigger an extension; AIC is reported as censored at kmax.
6. **Pass-2 sums keep only the PASTIS drift.** STLSQ and CV drift are not recomputed, because STLSQ is out of all new results. The CV numbers are therefore from the Oct 13 sums (same seeds and trajectories). The Drift-Sub/Trap diffusion sums differ slightly between the two runs, because the drift feeding them differs.
7. **Robust PASTIS was added** (it is not in the PASTIS paper) after the first DW look showed plain PASTIS failing. Plain PASTIS stays the primary rule in every table.
8. **Robust PASTIS pilot:**
   - degree ≤ half the maximum (DW ≤ 7, VdP ≤ 3, Lorenz sin-degree ≤ 2);
   - a_ii floored at 0.1 × mean;
   - a_ij clipped to keep each 2×2 block PSD;
   - drift term included for FD1/FD2 diffusion.
   The clipping was added after one Lorenz test gave an indefinite H. DW has no off-diagonal pairs, so it was unaffected.
9. **Thesis rules.** ε = 0.1 (the thesis gives none) and γ = 1.5 (from Ch. 5), with r_k = sqrt(RSS_full + Q_k).
10. **BIC** uses (k/2) log N with N = number of rows.
11. **FD1-bias predictions** are LS projections of the exact bias function onto the dictionary over the simulated states. For DW and VdP these equal the exact polynomial coefficients (difference < 1e-12); Lorenz uses a sin dictionary, so a projection is needed. "Pooled LS" fits all 1000 trajectories at once; its SE comes from 10 groups.
12. **The theory panels show the terms chosen by robust PASTIS** (it chooses the bias terms without the noise terms), plus the true terms.

# Addendum (Oct 26 2026) Weak form

Notebook: `05_weakform_results.ipynb` (built by `make_notebook_05.py`). Design: `results/weakform/WEAKFORM_DESIGN.md`. Code: `src/weakform.py`, `run_weakform.py`, `make_weakform_outputs.py`, `weakform_{checks,noise,calibration,calibration_explain,lorenz_gridcheck}.py`. Nothing in `results/pastis/`, `figures/pastis/` or notebook 04 was changed.

## Method (Eshwar & Honnavar, arXiv:2603.20904)
- **Rows.** Each strong estimator's per-point target y_n is multiplied by Gaussian bumps K_j(X_n) on a fixed grid (left point only) and summed over the trajectory: Σ_n K_j(X_n) y_n = Σ_n K_j(X_n) θ(X_n)ᵀc.
  - Grid sizes: DW 40 bumps, VdP 15² (203 kept), Lorenz 6³ (198 kept), each covering the 1st–99th percentile.
  - Estimators: WF1 ↔ FD1, WF2 ↔ FD2 (Richardson), WTr ↔ Trap, WDS ↔ DS.
  - With bumps replaced by the dictionary, the code reproduces the strong form to round-off.
  - The summed-generator form, Σ[ψ(X_{n+1}) − ψ(X_n)], telescopes and is degenerate, so it was not used.
- **Path.** The same MIOSR best-subset path and PASTIS settings as Oct 19 (p = 0.001, n0 = whole library). Rules:
  - plain: rows equally noisy;
  - PASTIS_h: noise equal per data point, the analogue of strong plain PASTIS;
  - weighted: row covariance from a weak pilot Σ̂, the analogue of robust PASTIS;
  - BIC.
- **Data.** The same 100 single-trajectory resamples as Oct 19 for DW and VdP. Lorenz is a **reduced run**: 10 resamples; 6 Δt (0.0002, 0.0003, 0.001, 0.006, 0.02, 0.1); path capped at k = 12, with "hit cap" counted as not exact; trapezoid pilot.

## Results (% exact, Δt ≤ 0.01)
| | strong plain | strong robust | weak plain | weak PASTIS_h | weak weighted |
|---|---|---|---|---|---|
| DW drift WF1/WF2/WTr | 75/91/78 | 100/99/100 | 33/56/35 | 100/100/100 | 100/100/100 |
| DW diffusion WF1/WF2/WDS/WTr | 0/4/1/2 | 74/86/98/95 | 23/43/28/28 | 83/93/93/93 | 90/98/99/99 |
| VdP drift | 94/100/95 | 95/100/100 | 5/7/7 | 100/100/100 | 96/100/100 |
| VdP diffusion | 0/87/27/56 | 0/100/78/100 | 0/3/1/2 | 0/98/67/98 | 0/95/81/100 |
| Lorenz drift (10 res.) | 50/100/100 | 50/100/100 | 0/0/0 | 50/100/100 | 50/100/100 |
| Lorenz diffusion (10 res.) | 0/75/42/100 | 0/75/52/100 | 0 | 0 | 0 |

- **A vs B (double-well diffusion): A, not B.**
  - Without any noise weighting (PASTIS_h), the weak form selects the true model 93% of the time (main grid) and 96–97% on a wide grid that gives the tails full weight.
  - But strong FD1 and DS fail as badly as FD2, and FD2's per-point noise is 3× FD1's uniformly in x. So the cause is not the difference order.
  - Our reading: it is the leverage that strong pointwise least squares gives tail points through the polynomial dictionary.
  - Weak "plain" (equal row noise) is not a fair analogue, because rows sum very different numbers of points. It would wrongly suggest B.
- **Coefficient error.**
  - DW diffusion: weak is 2–3× lower than strong robust (WTr 0.23% vs 0.38%; WF2 0.31% vs 0.51%).
  - VdP: about equal (diffusion 0.10% vs 0.12%).
  - Lorenz drift: equal (0.12% vs 0.13%).
- **Lorenz diffusion: the weak form fails** (≥ 86% error).
  - The bumps (width 6–8) average out the sin dictionary (period 2π), so constant, sin² and sin⁴ become collinear.
  - True-support least squares on the main grid gives 65–86% error, against 0.5% for the strong form. Finer 12³–18³ grids reach 8–29%.
- **Order.** WF1 ≈ 1 (local slopes 0.95–1.1); WF2 ≈ 1.4–2 (like FD2).
- **WF1 has fixed FD1-type extra terms** matching theory. For example, VdP Σ21 at Δt = 0.006: x1x2 −0.00368 vs −0.00375 predicted; x2² +0.00290 vs +0.00297.

## Calibration of weighted PASTIS (`results/weakform/calibration_explained.md`)
- **WF1 diffusion whitened residual ≫ 1 (Lorenz 400–2,000): this is the FD1 bias.**
  - Subtracting Δt·B1 from `src/theory.py` brings it back to 0.76–1.16.
  - The predicted excess equals the measured one (e.g. 2,260 vs 2,260).
- **Lorenz Δt = 0.006 ≪ 1: the WF2 pilot.** Its Σ̂ was 40–290× too large inside the bumps, because WF2 diffusion has a large O(Δt²) bias outside the sin dictionary.
  - It was replaced by a trapezoid pilot before the reduced run, and the old files are unused. With the trap pilot the residual is still 0.13–0.74, which makes weighted PASTIS conservative there.
  - DW and VdP are not affected.
- **Lorenz fine Δt 0.3–0.7.**
  - The WF2 covariance counts a drift cross-term that actually telescopes. Using u instead of u^b fixes it (0.42–0.77 → 0.98–1.42).
  - Pilot scatter inflates u ∝ a².
  - Both make weighted PASTIS conservative. The u-fix is not applied, because it changes DW/VdP by ≤ 10% and Lorenz cannot be rerun.
- **When to trust weighted PASTIS:** DW and VdP with WF2/WDS/WTr at Δt ≤ 0.02, and Lorenz drift. Not WF1, not Lorenz diffusion, not Δt ≥ 0.05.

## Timing
- DW: weak 162 s vs strong 124 s per resample.
- VdP: weak 995 s vs strong 3,081 s.
- Lorenz: 42 h of wall clock, but the machine was idle for 37.7 h of it. Compute time was about 5.0 h, roughly 38× the strong cost per Δt, driven by the WF1 diffusion paths running to the cap.
