**In plain English.** Strong-form plain PASTIS fails on double-well diffusion. The question is whether that is (A) an artefact of finite differencing or (B) bad data in the tails. **The answer is A, with a twist.**

- **The weak form works without any noise weighting.** On double-well diffusion it picks the true model 93% of the time (WF2, WDS, WTr; 83% for WF1), against 0–4% for strong plain PASTIS. On a grid that gives the noisy tails full weight it still gets 96–97%. So the tail data are usable.
- **The twist: it is not the order of the difference formula.** In the strong form, FD1 and DS fail just as badly as FD2. Our reading is that strong least squares lets the polynomial dictionary itself (x¹⁴ ≈ 5·10⁶ at |x| = 3) give the noisiest points enormous leverage. Weak bumps cap every point's weight at 1.
- **Caveat: weak "plain" PASTIS is not a fair comparison.** It treats every weak row as equally noisy. But rows are sums over very different numbers of points, so their noise levels differ by orders of magnitude. The fair analogue of strong plain PASTIS is PASTIS_h, which assumes equal noise per data point. Using weak plain would wrongly suggest B, and would also make VdP drift look broken (5–7% exact vs 100%).

**Strong vs weak form.**
- **Double well:** the weak form is better for diffusion. With weighting it gets 90–99% exact vs 74–98% for strong robust PASTIS, and its coefficient error is 2–3× lower.
- **Van der Pol:** the two forms are about equal (drift 96–100%; WF2/WTr diffusion 95–100%).
- **Lorenz (reduced run: 10 trajectories, 6 Δt):** drift is equal, 100% exact with 0.12% error. Diffusion fails completely in the weak form (0% exact). The bumps are about as wide as one period of the sin dictionary terms, so those terms can't be told apart. A cheap check shows that finer bumps help but stay 20–50× less accurate than the strong form.
- **Order of convergence:** WF1 is order 1 and WF2 approaches order 2 (local slopes 1.4–2), the same as FD1 and FD2.
- **Weighted PASTIS** can be trusted when the estimator's bias is below its noise and the pilot noise model is right locally. That covers WF2/WDS/WTr on the double well and Van der Pol at Δt ≤ 0.02 (Section 6). It does not cover WF1, where it correctly picks up the bias, or Lorenz diffusion.
