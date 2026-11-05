"""Builds and executes 03_miosr_results.ipynb (STLSQ -> MIOSR).
Needs the saved sums (run_sums.py) and fits (fit_sums.py).  Run:  python make_notebook_03.py"""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "03_miosr_results.ipynb")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Replacing STLSQ with the mixed-integer solver (MIOSR)

**Motivation.** Most of the odd results in the Wanner & Mezić reproduction came
from STLSQ's term selection, not from the estimators. This notebook uses the mixed-integer solver instead,
and plots (a) how often the right terms are selected (exact / extra / missing) and
(b) the **coefficient** error.

**What was done.**

| item | status |
|---|---|
| switch to MIOSR (PySINDy, Gurobi) | done for double well and Van der Pol; Lorenz not run (about 40 h with this setup) |
| plot: % exact / extra / missing terms over random resamples | done (Section 4) |
| coefficient error | done (Section 4) |
| explain the old third subplot (axis up to $10^{26}$) | Section 5 |
| reusable plotting | `plot_miosr.py` reads one results table; any new estimator that writes the same table gets the same plots |

Settings follow the paper (1000 trajectories per system, same step, length, $\Delta t$ grid and
dictionaries). The true coefficients are used **only for scoring**.
""")

md(r"""
## 1. How the code is organized

Three stages. Each stage reads the previous stage's files, so a later stage can be rerun
without redoing the earlier ones.

| stage | script | reads | writes |
|---|---|---|---|
| 1. simulate | `run_sums.py` | system settings (`src/systems.py`) | `results/sums/full/<system>/traj_XXXX.npz`: for each trajectory, $\Delta t$ and time block, the small regression sums ($\Theta^T\Theta$, $\Theta^T y$, ...), not the raw paths |
| 2. fit and score | `fit_sums.py` | the saved sums | `results/miosr/full_<system>_pool1_scores.csv`: one row per (resample, estimator, $\Delta t$, solver) with #extra, #missing and coefficient error |
| 3. plot | `plot_miosr.py` | the scores table | `figures/miosr/full_<system>_selection_{drift,diff}.png`, `..._coef_error.png` |

Inside `src/`: `systems.py` (the SDEs and dictionaries), `estimators.py` (the paper's
FD1 / FD2 / Drift-Sub / Trapezoidal estimators and STLSQ), `miosr_select.py`
(MIOSR + choosing the number of terms), `fit_miosr.py` (applies it to every estimator),
`truth.py` (true coefficients, scoring only). The earlier STLSQ-only results
(`02_full_reproduction.ipynb`, `figures/*.png`) are unchanged.

**How the number of terms $k$ is chosen.** MIOSR returns the best model *with exactly $k$
terms*. $k$ is picked by 5-fold cross-validation over contiguous time blocks of the
trajectory: fit on 4 blocks, score on the 5th, sweep $k = 0, 1, 2, \dots$, and take the
smallest $k$ within one standard error of the best (one-SE rule).
""")

code(r"""
import os, sys, time
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from IPython.display import Image, display
from systems import SYSTEMS, term_names
from pipeline_sums import unpack
import estimators as est, fit_miosr as fm, miosr_select as ms
pd.set_option('display.width', 200)

cfg = SYSTEMS['double_well']
names = term_names(cfg.drift_E)           # 1, x1, x1^2, ..., x1^14

def load_regression(traj, li=0, method='FD2'):
    # One trajectory, one dt level, one drift estimator: the full sums for STLSQ
    # and the 5 time-block systems for MIOSR + CV.
    z = unpack(np.load(f'results/sums/full/double_well/traj_{traj:04d}.npz'))
    dt = float(z['dts'][li])
    full = {k: z[k][li].sum(0) for k in z
            if np.ndim(z[k]) >= 2 and not k.startswith('alpha_') and k != 'dts'}
    blocks = [(A, B[:, 0], G) for A, B, G in
              [fm.drift_system(s, dt, method) for s in fm.level_blocks(z, li)]]
    return dt, full, blocks

def show(v):
    return '  '.join(f'{c:+.4g} {names[i]}' for i, c in enumerate(v) if c != 0)
""")

md(r"""
## 2. One regression, step by step

Double well: $dX = (0.5X - X^3)\,dt + (1 + X^2/4)\,dW$. True drift terms: $0.5\,x$ and
$-1\cdot x^3$. Dictionary: $1, x, \dots, x^{14}$ (15 candidates). Trajectory #3,
$\Delta t = 0.002$, FD-Ord 2 drift estimator.
""")

code(r"""
dt, full, blocks = load_regression(traj=3)
print(f'dt = {dt}')
print('STLSQ (paper threshold 0.005):', show(est.estimate_drift(full, dt, cfg.lam_drift)['FD2'][:, 0]))
print()
A = sum(b[0] for b in blocks); b = sum(b[1] for b in blocks); G = sum(b[2] for b in blocks)
for k in range(1, 5):
    S = ms.miosr_support(A, b, G, k)
    print(f'MIOSR best {k}-term model:', show(ms.restricted_fit(A, b, G, S)))
print()
k_hat, cv = ms.choose_k(blocks, kmax=10)
print('cross-validation loss by k (minus the minimum):', np.round(cv.mean(0) - cv.mean(0).min(), 1))
print('chosen k =', k_hat)
""")

md(r"""
STLSQ keeps 8 terms here; the true model has 2. MIOSR with the cross-validated $k$ returns
exactly $x$ and $x^3$. The next cell repeats this for the first 25 trajectories.
""")

code(r"""
rows = []
for t in range(25):
    dt, full, blocks = load_regression(traj=t)
    a = est.estimate_drift(full, dt, cfg.lam_drift)['FD2'][:, 0]
    v, k, _ = ms.select(blocks, kmax=10)
    terms = lambda u: ', '.join(names[i] for i in np.flatnonzero(u))
    rows.append(dict(traj=t, STLSQ_terms=terms(a), MIOSR_terms=terms(v)))
df = pd.DataFrame(rows)
print('exactly {x1, x1^3}:  STLSQ', (df.STLSQ_terms == 'x1, x1^3').sum(), '/ 25,',
      ' MIOSR', (df.MIOSR_terms == 'x1, x1^3').sum(), '/ 25')
df
""")

md(r"""
## 3. Full-scale setup

For each system: 1000 trajectories saved (stage 1). Then 100 resamples, each one trajectory
picked at random, refitted with MIOSR + CV and with STLSQ (the paper's thresholds) on the
*same* sums (stage 2). Run time: about 9 hours on a 10-core M4 for both systems.
""")

code(r"""
r = pd.concat([pd.read_csv(f'results/miosr/full_{s}_pool1_rates.csv').assign(system=s)
               for s in ['double_well', 'vdp']])
fine = {'double_well': 0.01, 'vdp': 0.002}
r = r[r.dt <= r.system.map(fine)]
t = (r.groupby(['system', 'target', 'method', 'solver'])
       .agg(exact=('exact', 'mean'), extra=('extra', 'mean'), missing=('missing', 'mean'),
            median_coef_err=('err_med', 'median'))
       .unstack('solver'))
print('Fine dt only (double well dt <= 0.01, VdP dt <= 0.002). Fractions of the 100 resamples.')
t.round(3)
""")

md(r"""
## 4. Results

### 4a. Double well, drift: how often the right terms are selected
Solid = MIOSR + CV, dashed = STLSQ. Rows: exactly the true terms / at least one extra / at
least one missing.
""")
code("display(Image('figures/miosr/full_double_well_selection_drift.png'))")
md(r"""
* Small $\Delta t$: STLSQ selects exactly $\{x, x^3\}$ in only 5–15% of resamples (almost always
  extra terms). MIOSR: 86–98%.
* As $\Delta t$ grows each estimator stops being exact, at about $\Delta t \approx 0.01$ (FD1),
  $0.04$ (FD2) and $0.08$ (Trapezoidal). Here the *estimator's* bias makes the extra terms
  real, so the higher-order estimators keep the correct model to larger $\Delta t$.
""")

md("### 4b. Double well: coefficient error $\\|\\hat c - c\\| / \\|c\\|$ per resample (median, 25–75% band)")
code("display(Image('figures/miosr/full_double_well_coef_error.png'))")
md(r"""
* Drift at $\Delta t = 0.002$: FD2 / Trapezoidal about 1.4% with MIOSR vs about 4.5% with STLSQ.
  The earlier mismatch ("second-order drift no better than FD1") was the spurious terms.
* Below $\Delta t \approx 0.01$ the drift error is flat: that is the finite-data limit of one
  trajectory, not $\Delta t$.
""")

md("### 4c. Van der Pol, diffusion: term selection")
code("display(Image('figures/miosr/full_vdp_selection_diff.png'))")
md(r"""
* STLSQ (threshold 0.02) misses a true term in 100% of resamples: the true coefficients
  0.01125 and 0.005 are below the threshold.
* MIOSR keeps them: FD2 / Trapezoidal exact in about 75–80%.
* FD1 is never exact, even at $\Delta t = 2\cdot10^{-4}$: its own $O(\Delta t)$ bias adds small
  terms (about $10^{-4}$) that the data can detect.
""")

md("### 4d. Van der Pol: coefficient error")
code("display(Image('figures/miosr/full_vdp_coef_error.png'))")
md(r"""
* Diffusion: STLSQ flat at 17.5%; MIOSR 0.13% (Trapezoidal / Drift-Sub) at the smallest
  $\Delta t$, about 100× better.
* Drift: STLSQ already selected well here; MIOSR gives the same error (0.85% vs 0.81%).
""")

md(r"""
## 5. Two checks on the earlier plots

**What did the old error plots measure?** Coefficients, not function values. The old $Err_m$
averaged the 1000 estimated coefficient vectors and compared the average with the truth,
so it measured the **bias** only. The new plots use the error of each single trajectory's
coefficients (bias plus noise), which is what one dataset would give.

**The third subplot and $10^{26}$.** It showed the spread of the coefficients across
trajectories vs trajectory length $T$. At $T = 1$ (Lorenz, $\Delta t = 0.08$) a trajectory has
11 data rows for 35 unknowns, so the regression is singular. The linear solver returned
garbage instead of an error (one trajectory gave coefficients near $2\times10^{16}$), and
squaring it gives about $10^{27}$. Points with fewer rows than unknowns ($T \le 10$) are
meaningless and are dropped.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": HERE}})
nbf.write(nb, NB)
print("wrote", NB)
