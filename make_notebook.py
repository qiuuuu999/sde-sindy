"""Builds and executes 02_full_reproduction.ipynb from the stored results.
Run after run_all.sh has finished:  python make_notebook.py"""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "02_full_reproduction.ipynb")
DISCUSSION = os.path.join(HERE, "notes", "notebook_discussion.md")

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Full-scale reproduction of Wanner & Mezić, *On Higher Order Drift and Diffusion Estimates for Stochastic SINDy* (arXiv:2306.17814v2)

**What the paper claims.** Stochastic SINDy estimates the drift $\mu$ and the diffusion
$\Sigma=\tfrac12\sigma\sigma^T$ of an SDE by regressing finite-difference estimates
onto a dictionary of candidate functions. The standard (Kramers–Moyal) estimates
$\mu\approx \Delta X/\Delta t$ and $\Sigma\approx \Delta X\Delta X^T/(2\Delta t)$ have a
bias that shrinks only **linearly** in the sampling period $\Delta t$. The paper proposes
estimators whose bias shrinks **quadratically**:

| | drift | diffusion |
|---|---|---|
| first order | FD-Ord 1, eq. (4.7) | FD-Ord 1, eq. (4.8); Drift-Sub, eq. (6.14) (still order 1, smaller constant) |
| second order | FD-Ord 2, eq. (6.4); Trapezoidal, eq. (6.9) | FD-Ord 2, eq. (6.16); Trapezoidal, eq. (6.18) |

**What we did.** We re-simulated the paper's three examples (Section 7) at the paper's
full scale: 1000 Euler–Maruyama trajectories per system, with the paper's step, length,
$\Delta t$ range, dictionaries and thresholds. For every trajectory and every $\Delta t$ we
estimated all coefficients separately, then computed the paper's error measures across
trajectories. Plain-language summary of the measures:

* $Err_m$ (the "mean error"): average the 1000 estimated coefficient vectors, then take the
  relative distance to the truth. This is the **bias**, the quantity that should scale like
  $\Delta t$ or $\Delta t^2$.
* $Err_{var}$: the spread of single-trajectory estimates around their average, relative to
  the size of the true coefficients.
* *MC noise floor* $=\sqrt{Err_{var}/n}$ with $n=1000$. Even with zero bias, averaging 1000
  noisy estimates leaves this much error. Once $Err_m$ reaches this line, the curve
  flattens. That flattening says nothing about the estimator's order.

**How it was computed (engineering).** The full paths are never stored. Each trajectory is
integrated in chunks of $2^{20}$ steps. For each $\Delta t$ the samples in a chunk are folded
into the sums that make up the normal equations ($\Theta_0^*\Theta_0$, $\Theta_0^*\Theta_1$,
$\Theta_0^*D_1$, …) and then discarded. The drift-subtracted and trapezoidal diffusion
estimators need the trajectory's own drift estimate. So each trajectory is generated twice
from the same seed (bit-for-bit identical, which the code checks), and the second pass
streams the drift-corrected sums. The estimators never see the true coefficients
(`src/truth.py` is used only for scoring). Code: `src/` and `run_full.py`. Tests: `tests/`.
""")

code(r"""
import os, sys, re, subprocess
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
from systems import SYSTEMS
from analysis import error_table, T_table, slope_table
from plots import figure_system
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
os.makedirs('figures', exist_ok=True)
""")

md(r"""
## 1. Setup taken from the PDF

The parameters below are read from the code that ran, and every one was checked against
the PDF. Where our setup notes disagreed with the PDF, we followed the PDF; those
cases are listed in `REPORT.md`.
""")

code(r"""
rows = []
for name in ['double_well', 'vdp', 'lorenz']:
    c = SYSTEMS[name]
    rows.append(dict(system=name, EM_step=c.h, T=c.T, n_traj=1000,
                     dt_min=c.dts.min(), dt_max=c.dts.max(), n_dt=len(c.dts),
                     drift_dict={k: len(v) for k, v in c.drift_variants.items()},
                     diff_dict=f"{len(c.diff_E)} ({'sin-monomials' if c.diff_sin else 'monomials'})",
                     lam_drift=c.lam_drift, lam_diff=c.lam_diff))
display(pd.DataFrame(rows))
""")

md(r"""
## 2. Tests on the Ornstein–Uhlenbeck process (run before anything large)

The tests in `tests/test_ou.py` check the following:
* Each drift estimator agrees with its **exact** infinite-data expectation on OU, to
  $10^{-10}$. For example, FD-Ord 1 gives exactly $-(1-e^{-\theta\Delta t})/\Delta t$.
  These population sums come from Gauss–Hermite quadrature and are passed through the same
  estimator code as the real runs.
* The **orders** on OU are 1 (FD1, Drift-Sub) and 2 (FD2, Trapezoid), for drift and for
  diffusion. The trapezoid/FD2 constant ratio is $1/4$, i.e. the paper's $1/12$ vs $1/3$.
* Chunked streaming (with tiny chunks, so many boundaries) reproduces estimates computed
  from a stored path to $10^{-9}$. This includes the length-$T$ checkpoints.
* End to end on Euler–Maruyama OU data: the means over trajectories match the exact
  expectations within 4 standard errors.
""")

code(r"""
r = subprocess.run([sys.executable, '-m', 'pytest', 'tests', '-q', '-s'], capture_output=True, text=True)
print(r.stdout[-1500:])
""")

md(r"""
## 3. Aggregate the 1000-trajectory results

This step writes `results/<system>_errors.csv` ($Err_m$, $Err_{var}$ and noise floor per
$\Delta t$ × method), `results/<system>_errors_vs_T.csv` and `results/slopes.csv`.
""")

code(r"""
E, TT = {}, {}
for name in ['double_well', 'vdp', 'lorenz']:
    E[name] = error_table(name, 'full'); E[name].to_csv(f'results/{name}_errors.csv', index=False)
    TT[name] = T_table(name, 'full'); TT[name].to_csv(f'results/{name}_errors_vs_T.csv', index=False)
    print(name, 'trajectories:', E[name].n_traj.iloc[0])
allE = pd.concat(E.values())
S = slope_table(allE)
S.to_csv('results/slopes.csv', index=False)
""")

def system_section(name, title, figs):
    md(f"## {title}")
    for target, variant, caption, fname in figs:
        code(f"""
fig = figure_system(E['{name}'], TT['{name}'], '{name}', '{target}', '{variant}',
                    {caption!r}, 'figures/{fname}.png'); plt.show()
""")
    code(f"""
t = E['{name}'].pivot_table(index='dt', columns=['target', 'variant', 'method'], values='Err_m')
display(t.style.format('{{:.2e}}').set_caption('Err_m, {name}'))
""")

system_section("double_well", "4. Double well (paper Sec. 7.1, Figs 7.1–7.2)", [
    ("drift", "main", "Double well: drift (cf. paper Fig. 7.1)", "dw_drift"),
    ("diffusion", "main", "Double well: diffusion, paper threshold λ=0.001 (cf. Fig. 7.2)", "dw_diffusion"),
    ("diffusion", "lam_div10", "Double well: diffusion, threshold λ=0.0001 (our addition)", "dw_diffusion_lam1e-4"),
])
system_section("vdp", "5. Noisy Van der Pol (paper Sec. 7.2, Figs 7.3–7.4)", [
    ("drift", "main", "Van der Pol: drift (cf. paper Fig. 7.3)", "vdp_drift"),
    ("diffusion", "main", "Van der Pol: diffusion, paper threshold λ=0.02 (cf. Fig. 7.4)", "vdp_diffusion"),
    ("diffusion", "lam_div10", "Van der Pol: diffusion, threshold λ=0.002 (our addition)", "vdp_diffusion_lam002"),
])
system_section("lorenz", "6. Noisy Lorenz (paper Sec. 7.3, Figs 7.5–7.6)", [
    ("drift", "deg4", "Lorenz: drift, monomials up to degree 4 (paper text) (cf. Fig. 7.5)", "lorenz_drift_deg4"),
    ("drift", "deg5", "Lorenz: drift, monomials up to degree 5 (paper's displayed list)", "lorenz_drift_deg5"),
    ("diffusion", "main", "Lorenz: diffusion, paper threshold λ=0.02 (cf. Fig. 7.6)", "lorenz_diffusion"),
    ("diffusion", "lam_div10", "Lorenz: diffusion, threshold λ=0.002 (our addition)", "lorenz_diffusion_lam002"),
])

md(r"""
## 7. Convergence orders

`slope_signal` is the least-squares slope of $\log Err_m$ against $\log\Delta t$. It uses
only the points where the bias is measurable ($Err_m > 3\times$ the MC noise floor) and
not saturated ($Err_m<0.5$). `slope_all_dt` uses every $\Delta t$; it is shown for
comparison but is contaminated by the noise floor. The paper predicts 1 for FD1 and
Drift-Sub, and 2 for FD2 and Trapezoid.
""")

code(r"""
show = S[['system','target','variant','method','slope_signal','n_pts','dt_lo','dt_hi','slope_all_dt',
          'Err_m_min_dt','noise_floor_min_dt','Err_m_max_dt']]
display(show.style.format({c: '{:.3g}' for c in show.columns if show[c].dtype.kind == 'f'}))
""")

md(r"""
## 8. Runtime
""")

code(r"""
log = open('results/run.log').read().splitlines()
for l in log:
    if ('tag=full' in l and ('START' in l or 'END' in l)) or 'ALL_DONE' in l:
        print(l)
""")

if os.path.exists(DISCUSSION):
    md(open(DISCUSSION).read())

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": HERE}})
nbf.write(nb, NB)
print("wrote", NB)
