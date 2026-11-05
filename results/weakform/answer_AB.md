**Answer to A vs B (double-well diffusion, Δt ≤ 0.01, 100 resamples).** By this test the answer is **A, not B**: the weak form works without robust weighting. But the mechanism is not finite-difference noise amplification.

* **Weak form with no noise weighting at all (PASTIS_h) picks the true diffusion model.**
  * On the main grid: 93% of resamples for WF2, WDS and WTr, and 83% for WF1. Strong plain PASTIS gets 0–4% with every estimator.
  * On the wide grid, where the noisy tails (|x| up to ≈ 3) get full bump weight: still 96–97% for WF2, WDS and WTr. WF1 drops to 69% because of its own O(Δt) bias, a separate issue.
  * Noise weighting adds only a little: weighted PASTIS gets 98–100%.
  * So the tail data are **not** unusable, which goes against B.
* **It is not about the order of the difference formula either** (against a literal A).
  * In the strong form, FD1 and DS use a single increment and fail as badly as FD2 (0–4%).
  * Phase 3 shows that FD2's per-point noise is 3× FD1's (1.5× once neighbouring correlations are counted). That factor is the same at every x, not larger at |x| ≈ 3.
* **What differs is how much weight each data point gets.** This is our reading, consistent with all the numbers above.
  * The strong-form normal equations weight point n by the dictionary itself, θ(Xₙ). Near |x| = 3, x¹⁴ ≈ 5·10⁶. So the few tail points, which also carry about 100× the noise variance, dominate the evidence for the high-degree terms.
  * Plain PASTIS assumes equal noise per point. It therefore overstates the information in those terms, and x¹⁰–x¹⁴ get in.
  * Weak rows weight points by bumps with maximum value 1, so no point has more leverage than its neighbours in the same bump. The same equal-noise assumption (PASTIS_h) then does little harm.
  * In short: strong plain PASTIS fails because pointwise regression with a high-degree polynomial dictionary gives the noisiest points the most leverage. That is closer to A ("an artefact of how the strong form uses the data") than to B ("the data there are bad").

**Caveat: is "plain" a fair comparison in the weak form? No, and that matters here.**
* Weak "plain" PASTIS treats all rows as equally noisy. It does fail: 23–43% exact on the main grid and 18–70% on the wide grid.
* But a weak row is a sum over data points. A bump in a busy region sums far more points than a bump in an almost empty one, so even with identical per-point noise the row variances differ by orders of magnitude, depending only on where the bumps sit and how they are normalised.
* Strong plain PASTIS assumes **equal noise per data point**. The weak rule with exactly that assumption is PASTIS_h, so the A-vs-B answer above uses PASTIS_h.
* Using weak "plain" instead would give the wrong answer (B). It would also make the weak form look broken on Van der Pol drift: 5–7% exact, against 100% for PASTIS_h and 94–100% for strong plain. VdP's 203 bumps range from dense regions to nearly empty ones.
