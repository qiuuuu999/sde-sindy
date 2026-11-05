"""Builds and executes 04_pastis_results.ipynb (k by PASTIS, not CV).
Needs run_sums.py (--drift-select pastis), fit_pastis_sums.py, make_tables_pastis.py,
plot_pastis.py and theory_bias.py outputs.  Run:  python make_notebook_04.py [--tag pastis]"""
import argparse
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="pastis")
ap.add_argument("--out", default=None)
a = ap.parse_args()
NB = a.out or os.path.join(HERE, "04_pastis_results.ipynb" if a.tag == "pastis"
                           else f"04_pastis_results_{a.tag}.ipynb")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

code(f"""
import os, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
import pastis
from systems import SYSTEMS
import make_tables_pastis as mt
pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90)
TAG = {a.tag!r}
PRE = lambda s: s if TAG == 'pastis' else f'{{TAG}}_{{s}}'
FIG = 'figures/pastis'
def fig(name):
    p = f'{{FIG}}/{{name if TAG == "pastis" else TAG + "_" + name}}'
    display(Image(p)) if os.path.exists(p) else print('(not available yet:', p, ')')
def have(system):
    return os.path.exists(f'results/pastis/{{PRE(system)}}_scores.csv')
sel = pd.read_csv('results/pastis/' + ('' if TAG == 'pastis' else TAG + '_') + 'selected_models.csv')
print('systems with PASTIS results:', [s for s in ['double_well', 'vdp', 'lorenz'] if have(s)])
""")

md(r"""
# Choosing the number of terms with PASTIS instead of cross-validation

## 1. What changed and why

**Background.** MIOSR gives the best model with exactly $k$ terms. The number of terms $k$ was
picked by 5-fold blocked cross-validation (CV) with the one-standard-error rule. That needed
about 2000 MIOSR solves per trajectory (Lorenz: about 40 h). It also kept small spurious
terms in 5–35% of fine-$\Delta t$ fits.

**Method.** For each regression column (one drift component, or one diffusion pair $\Sigma_{ij}$),
for each estimator and $\Delta t$:
1. Compute the **best-subset path** once, on all the data: for $k = 0, 1, \dots, 12$ the MIOSR
   support $S_k$, the refit coefficients, and the fit objective $Q_k$ ($Q_0$: all coefficients 0).
   No CV.
2. Noise scale: $s^2$ = residual variance per row of a plain least-squares fit of the target
   on the full dictionary, from the saved sums.
3. Information of the $k$-term model: $I_k = -Q_k / (2 s^2)$. For least squares, $I_k - I_j$ is the
   Gaussian log-likelihood gain (the paper's $I(B)$).
4. **PASTIS** (Gerardos & Ronceray, PRL 2025): $\hat k = \arg\max_k\, [\, I_k - k \log(n_0/p)\,]$
   with $p = 0.001$ and $n_0$ = size of the whole library of that target (drift: $d \times$ #terms;
   diffusion: #pairs $\times$ #terms).

The penalty $\log(n_0/p)$ per term is about 10–12 here. AIC's is 1. A superfluous term gains
$\tfrac12\chi^2_1$ of information. The largest such gain among the $n_0$ candidates is about
$\log n_0$, and $\log(n_0/p)$ lies above that maximum with probability about $1-p$.

Because the whole path is saved, the other rules cost nothing extra: PASTIS with $p = 0.01$,
PASTIS with $n_0$ = per-column library, AIC (penalty 1), BIC (penalty $\tfrac12\log N$), the
residual rules of Gurevich's dissertation (2025, Sec. 4.1), and a **robust PASTIS** (Section 3c).

**Caveats** (PASTIS is derived for the drift with constant noise):
* Using it for **diffusion** (squared increments: non-Gaussian, heteroscedastic) is our own extension.
* FD2 targets use overlapping two-step increments, so neighbouring rows are correlated.
  The $\chi^2$ calibration is only approximate there.
* Trapezoidal is an instrumental-variables problem. $s^2$ is the plain least-squares residual of
  the same target, used as a proxy.

**Runs.** Same pipeline and seeds as Oct 13. All three systems were re-simulated (1000
trajectories each), because the Drift-Sub / trapezoidal diffusion sums use the trajectory's own
drift, and that drift is now chosen by PASTIS. Fits use 100 single-trajectory resamples, the same
trajectories as the Oct 13 CV run. True coefficients are used only for scoring. STLSQ is not used.
""")

md("### One regression, step by step: the path, the information and the PASTIS choice")
code(r"""
P = mt.load_paths(PRE('vdp')) or mt.load_paths(PRE('double_well'))
system = 'vdp' if mt.load_paths(PRE('vdp')) is not None else 'double_well'
cfg = SYSTEMS[system]
nm = mt.names(system, 'diff'); cn = mt.col_names(system, 'diff')
li, c, r = 0, 0, 0                        # finest dt, first diffusion column, resample 0
base = 'diff__FD2'
Q = P[f'path_Q__{base}'][r, li, c]; Q = Q[~np.isnan(Q)]
s2 = P[f'path_s2__{base}'][r, li, c]
n0 = cfg.diff_E.shape[0] * len(cfg.pairs)
I = -Q / (2 * s2)
coef = P[f'path_coef__{base}'][r, li, c]
tab = pd.DataFrame({'k': np.arange(len(Q)),
                    'terms': [', '.join(nm[j] for j in np.flatnonzero(coef[k])) or '(none)' for k in range(len(Q))],
                    'gain I_k - I_{k-1}': np.r_[np.nan, np.diff(I)],
                    'PASTIS score I_k - k log(n0/p)': I - np.arange(len(Q)) * np.log(n0 / 1e-3),
                    'AIC score I_k - k': I - np.arange(len(Q))})
print(f'{system}, diffusion FD2, column {cn[c]}, dt = {P["dts"][li]:g}, resample {r}; '
      f'penalty per term log(n0/p) = log({n0}/0.001) = {np.log(n0/1e-3):.1f}')
print('PASTIS picks k =', P[f'k_{base}__PASTIS'][r, li, c], '; AIC picks k =', P[f'k_{base}__AIC'][r, li, c])
tab.round(1)
""")
md(r"""
The first few terms each gain thousands of units of information. After the true terms, each extra
term gains only a few units, well below the PASTIS penalty (about 12) but often above AIC's 1.
""")

md(r"""
## 2. Which model was selected

For each regression column, at five $\Delta t$ (finest, ~1e-3, ~6e-3, ~2e-2, coarsest), over the 100
resamples: % exactly right, % with $\ge 1$ extra term, % with $\ge 1$ missing term, the most frequent
extra terms (how often, and their mean coefficient when selected), and the most frequent full model.
CV = Oct 13 run (DW and VdP only). The full tables, all rules and all columns, are in
`results/pastis/selected_models.md` and `.csv`.
""")
code(r"""
cols = ['estimator', 'column', 'dt', 'exact', 'extra', 'missing', 'mean_k', 'true_k', 'top_extra', 'mode_model', 'mode_pct']
def show_sel(system, target, rule):
    g = sel[(sel.system == system) & (sel.target == target) & (sel.rule == rule)][cols]
    if g.empty:
        print(f'({system} {target} {rule}: not available)'); return
    print(f'--- {system}, {"drift" if target == "drift" else "diffusion"}, k chosen by {rule} ---')
    g = g.round(1).assign(dt=g['dt'].map('{:g}'.format))   # dt shown in full, not rounded
    display(g.reset_index(drop=True))
""")
md("### 2a. Van der Pol, diffusion: CV (Oct 13) vs PASTIS")
code("show_sel('vdp', 'diff', 'CV'); show_sel('vdp', 'diff', 'PASTIS'); show_sel('vdp', 'diff', 'PASTIS_rob')")
md("### 2b. Van der Pol, drift")
code("show_sel('vdp', 'drift', 'CV'); show_sel('vdp', 'drift', 'PASTIS')")
md("### 2c. Double well, drift and diffusion")
code("show_sel('double_well', 'drift', 'CV'); show_sel('double_well', 'drift', 'PASTIS')")
code("show_sel('double_well', 'diff', 'CV'); show_sel('double_well', 'diff', 'PASTIS'); show_sel('double_well', 'diff', 'PASTIS_rob')")

md(r"""
## 3. CV vs PASTIS

Solid with markers = PASTIS; dashed = CV (Oct 13); dotted = robust PASTIS (3c). Colour = estimator.
""")
code(r"""
r = pd.concat([pd.read_csv(f'results/pastis/{PRE(s)}_rates.csv').assign(system=s)
               for s in ['double_well', 'vdp', 'lorenz'] if os.path.exists(f'results/pastis/{PRE(s)}_rates.csv')])
fine = {'double_well': 0.01, 'vdp': 0.002, 'lorenz': 0.002}
rf = r[r.dt <= r.system.map(fine)]
t = (rf[rf.solver.isin(['CV', 'PASTIS', 'PASTIS_rob', 'BIC', 'AIC'])]
       .groupby(['system', 'target', 'method', 'solver'])
       .agg(exact=('exact', 'mean'), extra=('extra', 'mean'), missing=('missing', 'mean'),
            median_coef_err=('err_med', 'median')).unstack('solver'))
print('Fine dt only (DW dt <= 0.01, VdP and Lorenz dt <= 0.002); fractions of the 100 resamples, averaged over those dt.')
(100 * t[['exact', 'extra']]).round(0)
""")
code("(t[['median_coef_err']] * 100).round(2)  # median coefficient error, %")
md("### 3a. Van der Pol")
code("fig('vdp_selection_diff.png'); fig('vdp_selection_drift.png'); fig('vdp_coef_error.png')")
md("### 3b. Double well")
code("fig('double_well_selection_drift.png'); fig('double_well_selection_diff.png'); fig('double_well_coef_error.png')")
md(r"""
### 3c. Why PASTIS over-selects double-well diffusion terms, and a robust version

The double-well noise is strongly **heteroscedastic**: the variance of the diffusion target
$\Delta x^2/(2\Delta t)$ grows like $\Sigma(x)^2 \propto (1 + x^2/4)^4$, about 100× larger at
$|x| = 3$ than at $x = 0$. A high monomial ($x^{10}$–$x^{14}$) lives in those rare tail excursions.
Fitting it removes much more than one unit of tail noise. Its information gain is then far above
the $\tfrac12\chi^2_1$ that the PASTIS penalty assumes (gains of 10–200 instead of about 0.5), so
PASTIS keeps it.

**Robust PASTIS (our addition, not in the paper).** Same MIOSR path, same coefficients; only the
information is changed. We replace $Q_k/s^2$ by the heteroscedasticity-robust statistic
$W_k = \min_{\mathrm{supp}\, v \subseteq S_k} (b - Av)^T H^{-1} (b - Av)$, where
$H \approx \sum_n \mathrm{Var}(y_n \mid x_n)\, z_n z_n^T$. If the noise were constant ($H = s^2 G$), $W_k$
would equal $Q_k/s^2$. The shape of $\mathrm{Var}(y \mid x)$ comes from a rough pilot fit (FD2
diffusion, least squares on the low-degree half of the dictionary). Its scale comes from $s^2$.
The truth is not used. $H$ is one extra weighted Gram matrix per column, saved during the
simulation.
""")
code("fig('double_well_k_vs_dt.png'); fig('vdp_k_vs_dt.png')")

md("## 4. Lorenz (now affordable)")
code(r"""
if have('lorenz'):
    fig('lorenz_selection_drift.png'); fig('lorenz_selection_diff.png'); fig('lorenz_coef_error.png'); fig('lorenz_k_vs_dt.png')
    show_sel('lorenz', 'drift', 'PASTIS'); show_sel('lorenz', 'diff', 'PASTIS')
else:
    print('Lorenz results not available yet (see results/pastis_run.log).')
""")

md(r"""
## 5. Does FD1 still pick up extra diffusion terms? Theory vs data

**Prediction.** Expand $E[f(X_{t+\Delta t}) \mid X_t = x] = \sum_n \frac{\Delta t^n}{n!} L^n f(x)$ with the
generator $L = b\cdot\nabla + \tfrac12 a:\nabla^2$, $a = \sigma\sigma^T = 2\Sigma$. Then the FD1 diffusion
target $\Delta x\,\Delta x^T/(2\Delta t)$ has conditional mean

$$\Sigma + \tfrac{\Delta t}{2}\, b\, b^T + \tfrac{\Delta t}{4}\,\big[(\nabla b)\,a + a\,(\nabla b)^T + L a\big] + O(\Delta t^2),$$

and the FD1 drift target $\Delta x/\Delta t$ has mean $b + \tfrac{\Delta t}{2} L b + O(\Delta t^2)$.
The middle step, $L^2 g|_{y=x}$ for $g(y) = (y-x)_i (y-x)_j$, was checked symbolically against a direct
computation for all three systems. These are *real* terms of the FD1 estimator's population
model, so a consistent selection rule should find them once there are enough data.

For VdP, $\Sigma_{21}$ at $\Delta t = 0.006$, the prediction gives $+0.00297\,x_2^2$, $-0.00375\,x_1x_2$
and $-0.003\,x_1^2x_2^2$. Polynomial biases inside the dictionary are expanded exactly (sympy).
Lorenz's diffusion dictionary uses $\sin(x)$ monomials. There the polynomial bias cannot be
represented exactly, and we use its least-squares projection over a long simulated sample.

**Answer.** Yes. With PASTIS (and robust PASTIS), FD1 diffusion for VdP keeps $x_2^2$, $x_1x_2$ and
$x_1^2x_2^2$ in $\Sigma_{21}$ in 97–100% of fits at $\Delta t = 0.006$. Their fitted coefficients match the
prediction within a few percent (table below). The same holds for the five extra $\Sigma_{22}$ terms.
These terms are the estimator's own $O(\Delta t)$ bias, not selection noise. The extra high-degree
double-well terms that plain PASTIS keeps are different: their predicted and pooled coefficients are
about 0, and robust PASTIS drops them.
""")
code(r"""
b = open('results/pastis/' + ('' if TAG == 'pastis' else TAG + '_') + 'fd1_bias.md').read() \
    if os.path.exists('results/pastis/' + ('' if TAG == 'pastis' else TAG + '_') + 'fd1_bias.md') else '(not available)'
display(Markdown(b))
""")
code("fig('vdp_fd1_bias_diff.png'); fig('double_well_fd1_bias_diff.png'); fig('lorenz_fd1_bias_diff.png')")
code("fig('double_well_fd1_bias_drift.png'); fig('vdp_fd1_bias_drift.png'); fig('lorenz_fd1_bias_drift.png')")
code(r"""
# Direct answer: with PASTIS, how often does FD1 diffusion contain >= 1 extra term (any column)?
g = r[(r.target == 'diff') & (r.solver.isin(['CV', 'PASTIS', 'PASTIS_rob']))]
piv = (100 * g.pivot_table(index=['system', 'method', 'dt'], columns='solver', values='extra')).round(0)
for s in piv.index.get_level_values(0).unique():
    print(f'--- {s}: % of resamples with >= 1 extra diffusion term ---')
    display(piv.loc[s].unstack('method').loc[:, (slice(None), ['FD1', 'FD2', 'Trap'])].iloc[::3])
""")

md("## 6. Timing: CV vs PASTIS")
code(r"""
tm = pd.read_csv('results/pastis/' + ('' if TAG == 'pastis' else TAG + '_') + 'timing.csv')
tm.round(3)
""")
code(r"""
log = open('results/pastis_run.log').read().splitlines() if os.path.exists('results/pastis_run.log') else []
print('\n'.join(l for l in log if 'STAGE' in l or 'END' in l or 'ETA total' in l)[-6000:])
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=1800, kernel_name="python3", allow_errors=True).preprocess(
    nb, {"metadata": {"path": HERE}})
nbf.write(nb, NB)
print("wrote", NB)
