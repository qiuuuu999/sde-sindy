import json, base64, io, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---- figure: double-well diffusion, % exact (avg over dt <= 0.01, 100 resamples) ----
groups = ['FD1 / WF1', 'FD2 / WF2', 'Trap / WTr']
data = {
    'strong, no weighting': [0, 4, 2],
    'strong, weighted':     [74, 86, 95],
    'weak, no weighting':   [83, 93, 93],
    'weak, weighted':       [90, 98, 99],
}
colors = ['#c9c9c9', '#7f7f7f', '#9ecae1', '#2171b5']
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
x = np.arange(len(groups)); w = 0.2
for i, (lab, vals) in enumerate(data.items()):
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=colors[i])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha='center', va='bottom', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=11)
ax.set_ylim(0, 112); ax.set_ylabel('% of resamples with exactly the true terms')
ax.set_title('Double-well diffusion: how often the right model is picked')
ax.legend(frameon=False, fontsize=9, ncol=2, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, format='png'); png = buf.getvalue()
os.makedirs(f'{ROOT}/figures/weakform_short', exist_ok=True)
open(f'{ROOT}/figures/weakform_short/double_well_AB_simple.png', 'wb').write(png)
b64 = base64.b64encode(png).decode()

def md(text, attachments=None):
    c = {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}
    if attachments: c['attachments'] = attachments
    return c

cells = []
cells.append(md(r"""
# First try at the weak form (short version)

**In one sentence:** this notebook redoes the notebook 04 comparison with a weak-form version of the regression, and uses it to look again at the double-well question from notebook 04.

What was done:

1. Implemented a spatial weak form, following Eshwar & Honnavar, for all four estimators: FD1, FD2, DS, Trap became WF1, WF2, WDS, WTr.
2. Reran the same experiment as notebook 04: same trajectories, same MIOSR path, PASTIS to pick the terms.
3. Double well and Van der Pol: full run, 100 resamples. Lorenz: smaller run, 10 resamples and 6 time steps.
4. The tables show the coefficient sizes, and the main figure is drawn to be easy to read.
"""))
cells.append(md(r"""
## 1. The weak form used here

**Strong form (notebooks 03–04).** Each data point gives one noisy equation $y_n \approx \theta(X_n)^\top c$, where $y_n$ is the increment over $\Delta t$, or its square for diffusion. Least squares on these equations is the same as

$$\sum_n \theta(X_n)\, y_n \;=\; \sum_n \theta(X_n)\,\theta(X_n)^\top c .$$

**Weak form.** Same equations, but weighted by Gaussian bumps $K_j$ on a grid in state space instead of by the dictionary terms:

$$\sum_n K_j(X_n)\, y_n \;=\; \sum_n K_j(X_n)\,\theta(X_n)^\top c, \qquad j = 1,\dots,K .$$

- Each bump gives one equation: $K$ = 40 for the double well, 203 for Van der Pol, 198 for Lorenz.
- Each equation is a local average, so much of the noise averages out before the fit.
- The bump is evaluated at the start of the step, $X_n$, so it does not depend on the noise in that step.
- Check: if the bumps are replaced by the dictionary terms, the code gives exactly the strong-form result.

**Picking terms.** Same as notebook 04: MIOSR path plus PASTIS.
- *No weighting* assumes every data point has the same noise level, the same assumption as plain PASTIS in the strong form.
- *Weighted* estimates the noise level from a pilot fit, like robust PASTIS.

Note: simply treating every weak equation as equally noisy does not work. A bump in a busy region averages many more points than a bump in the tail.
"""))
cells.append(md(r"""
## 2. Is the double-well problem the method or the data?

In notebook 04, strong form with plain PASTIS almost never picked the right double-well diffusion model. Only robust, weighted PASTIS fixed it. Is that **(A)** an artefact of the method, or **(B)** tail data that is too noisy to use?

![double_well_AB_simple.png](attachment:double_well_AB_simple.png)

% exact for double-well diffusion, averaged over $\Delta t \le 0.01$, 100 resamples:

| estimator | strong, no weighting | strong, weighted | weak, no weighting | weak, weighted |
|---|---|---|---|---|
| FD1 / WF1 | 0 | 74 | 83 | 90 |
| FD2 / WF2 | 4 | 86 | 93 | 98 |
| Trap / WTr | 2 | 95 | 93 | 99 |

**What this says.**
- On the same data, the weak form picks the right model about 90% of the time with no weighting. So the tail data is usable, and the problem is mostly the strong form: answer (A).
- It is not the order of the difference formula, because FD1 fails as badly as FD2.
- Hypothesis, not tested yet: in the strong form, high powers like $x^{14}$, which is about $5\cdot 10^6$ at $x = 3$, give the few noisiest tail points a huge pull on the fit. In the weak form, each point only enters through local averages.
- Coefficient error also improves. Diffusion error at $\Delta t = 0.002$ is 0.31% for WF2 vs 0.51% for FD2, and 0.23% for WTr vs 0.38% for Trap, both weighted.
""", attachments={'double_well_AB_simple.png': {'image/png': b64}}))
cells.append(md(r"""
## 3. Strong vs weak on all three systems

Trap vs WTr, the most accurate estimator pair, both with weighting. % exact is averaged over $\Delta t \le 0.01$. The error is the median coefficient error at the finest $\Delta t$.

| system | part | strong % exact | weak % exact | strong error | weak error |
|---|---|---|---|---|---|
| Double well | drift | 100 | 100 | 1.43% | 1.97% |
| Double well | diffusion | 95 | 99 | 0.38% | 0.23% |
| Van der Pol | drift | 100 | 100 | 0.81% | 0.80% |
| Van der Pol | diffusion | 100 | 100 | 0.12% | 0.10% |
| Lorenz | drift | 100 | 100 | 0.13% | 0.12% |
| Lorenz | diffusion | 100 | 0 | 0.17% | 86% |

Lorenz has only 10 resamples, so its percentages move in steps of 10.

- **Double well:** weak is better for diffusion and similar for drift.
- **Van der Pol:** about the same.
- **Lorenz:** drift is the same, but the weak form fails on diffusion. See section 4.
"""))
cells.append(md(r"""
## 4. Why the weak form fails on Lorenz diffusion

- The Lorenz diffusion dictionary is built from sine terms, and $\sin$ repeats every $2\pi \approx 6.3$.
- The bumps are about 6–8 wide, so each bump averages over about one full period. After that, $\sin^2 \approx 1/2$ and $\sin^4 \approx 3/8$. They look like constants and can't be told apart.

Quick check: fit only the true terms, one trajectory, $\Delta t = 0.001$. Relative error:

| bumps | $\Sigma_{11}$ | $\Sigma_{22}$ | $\Sigma_{33}$ |
|---|---|---|---|
| 6×6×6, as used | 70% | 86% | 65% |
| 12×12×12 | 8% | 13% | 29% |
| strong form | 0.5% | 0.6% | 0.5% |

Narrower bumps help a lot, but the weak form is still much worse than the strong form here. This is a limit of wide spatial bumps with an oscillating dictionary, not a bug.
"""))
cells.append(md(r"""
## 5. Things that behave as expected

- **Order.** WF1 error goes like $\Delta t$, with slope ≈ 1. WF2 gets close to $\Delta t^2$, with local slopes 1.4–2. This is the same as FD1 and FD2.
- **FD1 bias.** WF1 keeps the same extra terms as FD1, and their size matches the FD1 bias formula. Example, Van der Pol $\Sigma_{21}$ at $\Delta t = 0.006$: the $x_1 x_2$ term is fitted at −0.00368, against −0.00375 predicted.
"""))


nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']): c['id'] = f'c{i:02d}'
out = f'{ROOT}/05b_weakform_short.ipynb'
json.dump(nb, open(out, 'w'), indent=1, ensure_ascii=False)
print('wrote', out, os.path.getsize(out), 'bytes;', len(cells), 'cells')
