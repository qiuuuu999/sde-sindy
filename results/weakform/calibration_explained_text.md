**How to read the table.** Each cell of `calibration_weighted.md` is *true / full*:
- *true* = whitened residual of the true model per row, with the row covariance C that weighted PASTIS uses;
- *full* = the same for the full-library fit, per degree of freedom.

Both should be ≈ 1. The table was made with the **WF2 pilot for every system**. `calibration_explained.md` redoes it (trajectory 459) under three choices of C:
1. the pilot the run actually used;
2. an *oracle* C built from the true a and b;
3. the oracle C after subtracting the theory bias rows Σₙ K(Xₙ) δ(Xₙ).

**Pattern 1 — WF1 diffusion far above 1 (and DS-type on the double well).** This is the FD1 bias, exactly as guessed, and nothing else.
- With the oracle C, subtracting the first-order theory bias brings *true* back to about 1 in every case at fine Δt. The bias is δ = Δt·B1 = Δt[½bbᵀ + ¼((∇b)a + a(∇b)ᵀ + La)] from `src/theory.py`, plus Δt²·B2 for DW and VdP.
  - DW: 0.95 (Δt = 0.002) and 0.81 (Δt = 0.02).
  - VdP: 0.90–1.15.
  - Lorenz: 0.76–1.16 at Δt = 0.0002.
- The excess predicted from the bias alone (δᵀC⁻¹δ/K) matches the measured excess.
  - Lorenz Σ22 at Δt = 0.0002: 2,260 predicted vs 2,260 measured.
  - VdP Σ22 at Δt = 0.006: 863 predicted vs 858 measured.
  - DW at Δt = 0.02: 12.0 predicted vs 11.1 measured.
- The dominant piece is ½Δt·bbᵀ. Its whitened size grows like T·Δt·|b|⁴/Σ², which is why Lorenz (|b| ≈ 50–150) is worst by orders of magnitude.
- On the double well the drift-subtracted estimator removes ½bbᵀ but keeps Δt/4·(2b′a + La). There b′ = ½ − 3x² is large (−11.5 at |x| = 2), so WDS is *more* biased than WF1, where ½b² partly cancels it. Its predicted excess is 32.5 against 26.8 measured at Δt = 0.02, with 1.2 left after subtraction.
- For DW and VdP the bias is polynomial, i.e. inside the dictionary (*full* ≈ 1). Weighted PASTIS therefore correctly sees it as signal and adds exactly the predicted bias terms. These are the fixed extra terms of VdP WF1 Σ21/Σ22 (x1x2, x2², x1³x2, …), within 2–12% of the FD1 prediction.
- For Lorenz the bias ½bbᵀ is polynomial and the diffusion dictionary is sin-based, so nothing can absorb it (*full* = 300–2,200 too). Weighted PASTIS keeps adding terms until the cap: WF1 diffusion hits k = 12 in 90–100% of fits at Δt ≤ 0.02. This is real bias, not a bug.

**Pattern 2 — Lorenz at Δt = 0.006: everything except WF1 far below 1.** The cause is the WF2 pilot, and it was already fixed for the current Lorenz run.
- **The formulas are not the problem.** With the oracle C, WTr diffusion calibrates to 0.86–1.26 and drift to ≈ 1. So the C formulas and their Δt scaling are correct.
- **Why the WF2 pilot fails.** At Δt = 0.006 the WF2 diffusion target has a large O(Δt²) bias: even with the oracle C, its rows give 11–77. That bias is polynomial and lies outside the sin dictionary, so the full-library least-squares pilot is badly distorted.
  - 46–52% of the data points get a negative raw Σ̂, which is then floored.
  - Where the bumps are, Σ̂ is 40–290× too large (bump-weighted), even though its plain data mean is only 1.0–1.24× the truth.
  - Drift C is ∝ a and diffusion C is ∝ u ∝ a². So C was 40–290× too large for drift (calibration 0.004–0.02) and 10³–10⁵× too large for diffusion (1e-5 to 1e-3).
- **The fix is already in the current run.** Before the reduced Lorenz run started, Lorenz was switched to a trapezoid pilot (WTr drift + WTr diffusion).
  - The 19 files made with the WF2 pilot were moved to `lorenz_oldpilot_partial` and are not used. They cover only L00–L02, where the WF2 pilot is fine anyway (1.07–1.24× bump-weighted).
- **What is left with the trap pilot at Δt = 0.006.** Σ̂ is 1.5–2.5× too large.
  - Calibration is 0.36–0.74 for drift and 0.13–0.25 for WTr diffusion.
  - So the current Lorenz weighted PASTIS at Δt ≥ 0.006 is **conservative**: its information is understated by 2–8×, and it picks too few terms rather than too many.
- **DW and VdP are not affected.** The WF2, trapezoid and oracle C give the same calibration there: 0.67–1.15 for VdP at Δt = 0.0002 and 0.006, and 0.74–1.15 for DW with WF2/WTr at Δt ≤ 0.02. No rerun was needed.
  - At VdP Δt = 0.1 even the oracle C is far off (WTr 3–18). That is estimator bias, not the pilot.

**Pattern 3 — Lorenz, fine Δt: WF2 / WDS / WTr at 0.3–0.7.** Both causes make C too large, so they make weighted PASTIS conservative.
- **(a) WF2 only: the covariance formula double-counts a drift term.**
  - In 4q1 − q2, the part linear in the noise is 4bΔt(ξₙ − ξₙ₊₁). It telescopes in a smoothly weighted sum over n.
  - The code nevertheless uses u^b (which includes Δt·a·b²) with the weight 3Kₙ − Kₙ₋₁, as if it did not.
  - This is harmless when Δt·b² ≪ a: for DW and VdP the calibration changes by at most about 10% at fine Δt. For Lorenz, Δt|b|²/a ≈ 0.5–2.
  - With u in place of u^b, the Lorenz oracle WF2 calibration goes from 0.42–0.77 to 0.98–1.42.
- **(b) All three: pilot scatter.**
  - The pilot is right on average (1.06–1.24× bump-weighted) but noisy point by point: its 10–90% ratio range is 0.2–5. Where the true a22 = (1 + sin x3)² is near 0, the floored pilot is about 100× too large.
  - Since u ∝ a², this inflates C by 1.1–1.9×.
  - WTr calibration is 0.88–1.17 with the oracle C and 0.59–1.01 with the pilot.
- **Does it matter?**
  - The information is scaled by 0.3–0.7, which is like raising the penalty log(n0/p) = 12.3 by a factor 1.4–3. That means fewer false terms and a small risk of missing weak true ones.
  - In the Lorenz results it changes nothing. WF2 and WTr drift are 100% exact at Δt ≤ 0.006 under both PASTIS_h and weighted PASTIS.
  - Lorenz diffusion fails under every rule, including PASTIS_h, which estimates its own scale and is unaffected by C. So the diffusion failure has a different cause (the bump width; see the Lorenz section).
  - **Next time:** use u instead of u^b in the WF2 diffusion C. This is a one-line change plus one extra Gram matrix. It was not applied now because it would change the code behind finished results, and it moves DW and VdP by ≤ 10%.

**When can weighted PASTIS be trusted?** It needs two things.
- **The estimator has no bias larger than its noise at that Δt.** That holds for WF2, WDS and WTr at fine to moderate Δt. It does not hold for WF1, whose O(Δt) bias weighted PASTIS reliably picks up as real signal.
- **The pilot noise model is right locally.** That needs a pilot built from a low-bias estimator at that Δt. The WF2 pilot fails on Lorenz at Δt ≥ 0.006; a trapezoid pilot is better but still 1.5–2.5× high.

Where it can be trusted:
- **DW and VdP with WF2/WDS/WTr at Δt ≤ 0.02:** calibration 0.67–1.15. Here weighted PASTIS is trustworthy and the best of the weak rules.
- **Lorenz drift at Δt ≤ 0.006:** also trustworthy.
- **Lorenz diffusion, any WF1 fit, and anything at Δt ≥ 0.05:** not trustworthy.

There is a truth-free check that can be run on real data: the full-library whitened residual per degree of freedom (*full*).
- **≫ 1:** the estimator's bias lies outside the dictionary, and weighted PASTIS will run to the cap.
- **≪ 1:** C is too large, and weighted PASTIS is conservative.
- **≈ 1** is necessary but not sufficient. The DW and VdP WF1 fits pass this check because their bias lies inside the dictionary.
