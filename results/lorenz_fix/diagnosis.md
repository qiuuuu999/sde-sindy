# Stage 1 diagnosis: why weak-form Lorenz diffusion fails

Setup: trajectories 450–459 (cached; same seeds as the main run), WTr diffusion with the TRUE drift fed, true-support least squares, as in `weakform_lorenz_shapecheck.py`. Errors are medians over the 10 trajectories. All numbers: `stage1_numbers.txt` (script `lorenz_fix/stage1_diag.py`).

**Note:** trajectory 459 is an unlucky one. Over 10 trajectories the median 6³ error at dt = 0.001 is 34 / 33 / 32% (Σ11 / Σ22 / Σ33), not 70 / 86 / 65%. The strong form gets 0.6 / 0.3 / 0.7%.

## 1. Is the system solvable without noise? Yes.

- Replacing the target by the noise-free left-point value Z^T 2Σ_true(X_n) gives 0.3 / 0.1 / 0.4% error on 6³ at dt = 0.001, the same as the strong form.
- Feeding only the noise part (actual target minus the noise-free one) reproduces the full error (34 / 33 / 32%).
- So the instruments can separate the terms on noise-free data. The failure is the noise being amplified.

## 2. Bias or variance? Mostly variance, but averaging trajectories does not fix it.

- On 6³ at dt = 0.001, the trajectory-to-trajectory spread is 35 / 34 / 51% of |c|. The bias of the 10-trajectory mean estimate is 18 / 23 / 8%.
- Pooling the rows of all 10 trajectories makes it *worse*: 53 / 28 / 71%. For the strong form, pooling gives 0.1%.
- The row noise itself is independent across trajectories: |Σ_t ε_t| / √(Σ|ε_t|²) = 0.8, where 1 means independent and 3.2 means systematic.
- The cause is that the separating signal in A is itself random. On 6³ the smallest singular value of the column-normalised A is 2.2e-3 per trajectory but 8.7e-4 pooled (2.5× smaller; 12³: 3.3×; √10 = 3.2). For the strong form it is unchanged (0.107).
- In expectation the weak A is (almost exactly) rank-deficient. Each trajectory can tell the terms apart only through random fine-scale fluctuations in where it spends its time.

## 3. Collinearity: yes. The near-null direction is "constant − sin²", exactly as guessed.

For Σ11 (terms 1, s2, s1², s2²), dt = 0.001:

| | smallest singular value | cond | near-null vector (1, s2, s1², s2²) | cos(col 1, col s2²) |
|---|---|---|---|---|
| strong | 0.107 | 16 | +0.81, 0.00, −0.41, −0.41 | 0.980 |
| 6³ | 0.0022 | 840 | +0.74, 0.01, −0.08, −0.67 | 0.99997 |
| 12³ | 0.0078 | 220 | +0.82, 0.00, −0.41, −0.40 | 0.99984 |

- The direction is "1 ≈ s1² + s2²" in all three cases. That is natural, since sin² averages to ½. The weak rows make it 50× closer to null.
- Σ22 is the same, with direction (1, s3²) = (0.71, −0.71).
- **The mechanism is quantitative.** A Gaussian bump of width w multiplies the frequency-k content of the data by exp(−k²w²/2). sin² = ½ − ½ cos 2x.
    - At the 6³ widths (6.2 / 7.9 / 6.8), frequency 2 is attenuated by 1e-34 to 1e-54, and frequency 1 by 1e-8 to 1e-14.
    - At 12³ (2.8 / 3.6 / 3.1), frequency 2 is attenuated by 1e-7 to 1e-11.
    - So, in expectation, a bump row sees sin² as exactly ½. Whatever separation is left comes from fine structure in the occupation measure (the attractor is thin, so its density is not smooth at scale π) and from sampling noise.
- Bump × polynomial cannot change this: a polynomial factor only multiplies the Fourier transform by powers of k, which never beats exp(−k²w²/2). This explains why the Nov 3 orders 1 and 2 barely helped.
- Narrower bumps (12³, 18³) help, but they plateau: frequency 2 is still attenuated by 1e-3 or more at w ≈ 2.

## 4. Which rows carry the error? Not edge bumps. The busy rows carry it, roughly in proportion to their data.

- On 6³ at dt = 0.001:
    - 68% of the rows are edge bumps, and they carry only 25% of ||B − A c_true||².
    - The top 10% of rows carry 57%. Their median mass is 3.8× the median mass, and corr(log mass, log r²) = 0.4.
    - Dropping the top-10% residual rows moves Σ11 from 34% to 28% only.
- On 12³, the top 10% carry 69%, and dropping them gives 15% → 7%.
- Per row, the noise is tiny: |r| / |A c| has a median of 0.3% and a maximum of 1.6%. The 100× amplification comes from the collinearity in Q3, not from bad rows.

## 5. Row scaling: plain normalisation by mass does nothing useful; full whitening does a lot.

| 6³, dt = 0.001 (Σ11 / Σ22 / Σ33, %) | error | cond |
|---|---|---|
| none | 34 / 33 / 32 | 1.5e5 |
| ÷ mass | 40 / 23 / 33 | 7e4 |
| ÷ √mass | 35 / 27 / 32 | 9e4 |
| **GLS with C_h = Σ_n K K^T (PASTIS_h covariance)** | **6.3 / 3.3 / 6.5** | 9e2 |
| 12³, GLS with C_h | 1.3 / 2.3 / 0.8 | 3e2 |

- Same pattern at dt = 0.006 and 0.02. Diagonal scaling changes little. Whitening with the full K × K row covariance C_h cuts the error 5–10×.
- **Why GLS works.** GLS with C_h = Z^T Z is two-stage least squares with the bumps as instruments. It projects the dictionary onto the span of the bumps instead of averaging it inside each bump.
    - With strongly overlapping bumps, that span can rebuild finer detail through large, cancelling coefficients.
    - Plain LS on the rows cannot do this.
- The weak-form pipeline already builds C_h for PASTIS_h selection. It uses the plain row LS only for the coefficients.

## In short

- The bumps are low-pass filters. With widths of 3–8 they erase the frequency-2 part of sin², so in expectation the constant and the sin² columns become identical.
- The fit separates them only through fine-scale noise in the occupation density, and the row noise is then amplified by about 100×.
- Two fixes follow:
    - (a) put the dictionary's frequencies into the test functions (bump × sin / cos, or bump × dictionary);
    - (b) fit by GLS / 2SLS, which projects onto the span of the bumps instead of averaging within them.
