"""Builds and executes 05_weakform_results.ipynb (weak form of the
notebook 04 comparison).  Needs run_weakform.py, weakform_checks.py, weakform_noise.py
and make_weakform_outputs.py outputs.  Run:  python make_notebook_05.py
The plain-English summary and the A-vs-B answer are read from
results/weakform/summary.md and results/weakform/answer_AB.md (written after the run)."""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "05_weakform_results.ipynb")
WRES = os.path.join(HERE, "results", "weakform")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))


def text(name, fallback):
    p = os.path.join(WRES, name)
    return open(p).read() if os.path.exists(p) else fallback


code("""
import os, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 120)
W = 'results/weakform'
FIG = 'figures/weakform'
def fig(name):
    p = f'{FIG}/{name}'
    display(Image(p)) if os.path.exists(p) else print('(not available yet:', p, ')')
def mdfile(name, section=None):
    p = f'{W}/{name}'
    if not os.path.exists(p):
        print('(not available yet:', p, ')'); return
    txt = open(p).read()
    if section is not None:                       # keep only the '## ...' blocks whose title contains `section`
        blocks = txt.split('\\n## ')
        txt = '\\n'.join('## ' + b for b in blocks[1:] if section in b.split('\\n')[0])
    display(Markdown(txt))
def rates_table(system, dts=None, target=None, variant='main'):
    \"\"\"% exact and median coefficient error: strong (plain, robust PASTIS) vs weak (plain, PASTIS_h, weighted).\"\"\"
    p, ps = f'{W}/{system}_rates.csv', f'{W}/{system}_strong_rates.csv'
    if not os.path.exists(p):
        print('(not available yet)'); return
    w = pd.read_csv(p); w = w[w.variant == variant]
    if not len(w):
        print('(not available yet:', system, variant, ')'); return
    s = pd.read_csv(ps) if os.path.exists(ps) else None
    strong_of = {'WF1': 'FD1', 'WF2': 'FD2', 'WTr': 'Trap', 'WDS': 'DS'}
    if dts is None:
        allt = np.sort(w.dt.unique())
        dts = sorted({allt[0], allt[np.argmin(abs(np.log(allt / 1e-3)))], allt[np.argmin(abs(np.log(allt / 6e-3)))],
                      allt[np.argmin(abs(np.log(allt / 2e-2)))], allt[-1]})
    rows = []
    for tg in (['drift', 'diff'] if target is None else [target]):
        for m in sorted(w[w.target == tg].method.unique(), key=['WF1', 'WF2', 'WDS', 'WTr'].index):
            for dt in dts:
                r = dict(target=tg, weak=m, strong=strong_of[m], dt=dt)
                for form, df, rules in (('strong', s, ['PASTIS', 'PASTIS_rob']), ('weak', w, ['PASTIS', 'PASTIS_h', 'PASTIS_w'])):
                    if df is None: continue
                    for ru in rules:
                        q = df[(df.target == tg) & (df.method == (m if form == 'weak' else strong_of[m])) & (df.rule == ru) & np.isclose(df.dt, dt)]
                        lab = {'PASTIS': 'plain', 'PASTIS_rob': 'robust', 'PASTIS_h': 'h', 'PASTIS_w': 'w'}[ru]
                        r[f'{form} {lab} %exact'] = q.exact.iloc[0] if len(q) else np.nan
                        r[f'{form} {lab} err'] = q.err_med.iloc[0] if len(q) else np.nan
                rows.append(r)
    t = pd.DataFrame(rows)
    fmt = {c: ('{:.0f}' if 'exact' in c else '{:.2e}') for c in t.columns if 'exact' in c or ' err' in c}
    display(t.style.format(fmt, na_rep='–').hide(axis='index'))
""")

md("# The weak form of the strong-vs-selection comparison\n\n## 0. Summary\n\n"
   + text("summary.md", "*(summary is written after the run finishes)*"))

md(r"""
## 1. What the weak form is here

**Strong form (notebooks 03–04).** Each data point $n$ gives one noisy equation: the increment $\Delta X_n$ (or $\Delta X_n^2$) divided by $\Delta t$ ≈ the drift (or diffusion) at $X_n$. Least squares on the dictionary multiplies every equation by the dictionary terms $\theta(X_n)$ and sums over $n$.

**Weak form (Eshwar & Honnavar, arXiv:2603.20904).** The same equations are multiplied by smooth **bumps** $K_j(X_n)$ (Gaussian test functions on a grid in state space) and summed over the whole trajectory. Each bump gives one equation (row):

$$\sum_n K_j(X_n)\, y_n \;=\; \sum_n K_j(X_n)\, \theta(X_n)^\top c \qquad (j = 1, \dots, K).$$

Here $y_n$ is the same target as in the strong form: $\Delta X/\Delta t$ for WF1, Richardson $(4\Delta X_n - (X_{n+2}-X_n))/(2\Delta t)$ for WF2, and so on. With $K$ = 40 (double well), 203 (Van der Pol) or 198 (Lorenz) rows for 15–35 unknowns per column, the fit is least squares on the rows. Drift and diffusion are separate regressions, as in the paper.

* **The bump sits on the left point $X_n$** (it is a weight). This keeps every row unbiased: the bump at time $n$ knows nothing about the noise $\Delta W_n$.
* **Why not the "generator" form.** Rows $\sum_n[\psi_k(X_{n+1}) - \psi_k(X_n)]$ with bump observables telescope to $\psi_k(X_{\rm end}) - \psi_k(X_0)$. For one long stationary trajectory they carry no usable information: least squares returns about 0. Phase 1 shows this numerically.
* **Check:** with the bumps replaced by the dictionary itself, the weak code reproduces the strong form exactly.

**Estimators (weak ↔ strong):** WF1 ↔ FD1, WF2 ↔ FD2 (Richardson), WTr ↔ Trap (regressor ½(θ(X_n)+θ(X_{n+1})), instrument at $X_n$), and WDS ↔ Drift-Sub (paper eq. 25). Every strong estimator has a counterpart.

**Selection rules on the same MIOSR best-subset path** ($p = 0.001$, $n_0$ = whole library):
* **plain PASTIS** — every row equally noisy, one $s^2$ from the residual (the standard definition);
* **PASTIS_h** — noise variance the same at every **data point** (what strong plain PASTIS assumes). Rows are sums, so a bump in a busy region is noisier than one in an empty region; PASTIS_h accounts for that, but it does **no** noise weighting by $x$;
* **weighted PASTIS** — row covariance from a weak-form pilot fit of $\Sigma(x)$ (the analogue of robust PASTIS, no finite-difference pilot);
* **BIC** — reference.

Details and formulas: `results/weakform/WEAKFORM_DESIGN.md`.
""")

md("## 2. Correctness gate")
code("""
idn = pd.concat([pd.read_csv(f'{W}/phase1_identity_{s}.csv').assign(system=s) for s in ['double_well', 'vdp']
                 if os.path.exists(f'{W}/phase1_identity_{s}.csv')])
print('(a) identity: weights = dictionary -> strong form.  Largest relative difference over the tested dt:')
display(idn.groupby(['system', 'kind']).max_rel_diff.max().to_frame().style.format('{:.1e}'))
""")
md("""
The sums agree to round-off (about 1e-14). The full-library coefficients agree to about 1e-9 (double well) and 1e-11 (Van der Pol). That is the limit set by the conditioning of the degree-14 / degree-6 dictionaries.
""")
code("mdfile('phase1_degeneracy_double_well.md')")
md("""
**(b) Bias check and (c) order check.** Rows are pooled (summed) over trajectories and fitted by plain least squares, with no selection. The strong form is pooled over the **same** trajectories from the saved Oct 19 sums.
* "full library": all terms fitted.
* "true support": only the true terms fitted. This is a diagnostic that uses the truth, to separate bias from variance.
""")
code("""
for s in ['double_well', 'vdp', 'lorenz']:
    for tag in ['rows', 'main']:
        p = f'{W}/phase1_slopes_{tag}_{s}.csv'
        if os.path.exists(p):
            print(f'{s}: pooled over', 'the rows-only runs' if tag == 'rows' else 'the 100 resample trajectories')
            t = pd.read_csv(p)
            display(t.pivot_table(index=['target', 'estimator'], columns='form',
                                  values=['slope_true_support', 'slope_full_library']).round(2))
            print('dt range:', t.groupby('target')[['dt_lo', 'dt_hi', 'range']].first().to_dict('index'))
            fig(f'{s}_order_{tag}.png')
            break
""")
code("""
for s in ['double_well', 'vdp']:
    for tag in ['rows', 'main']:
        if os.path.exists(f'{W}/phase1_bias_{tag}_{s}.md'):
            mdfile(f'phase1_bias_{tag}_{s}.md'); break
""")

md("## 3. Double well: strong vs weak, and the A-vs-B question")
code("fig('double_well_exact.png'); fig('double_well_coef_error.png')")
code("rates_table('double_well')")
md("""
**The A-vs-B test.** On the main grid the bumps cover the 1st–99th percentile of $x$ (±1.71). Data at $|x| \\gtrsim 2$, where the noise variance is largest, then get almost no weight. The test-function support is therefore itself a down-weighting of the tails.

The **wide** grid (60 bumps on the 0.05–99.95% range) gives the tails full weight (max 1). The decisive comparison is the weak form *without* noise weighting (PASTIS_h) on the wide grid.
""")
code("fig('double_well_AB.png')")
code("rates_table('double_well', target='diff', variant='wide')")
code("fig('double_well_exact_wide.png'); fig('double_well_exact_paperh.png')")
md(text("answer_AB.md", "*(the A-vs-B answer is written after the run finishes)*"))
md("**Which models were selected (weak form, with fitted coefficients).**")
code("mdfile('selected_models_weak.md', section='double_well')")

md("## 4. Van der Pol")
code("fig('vdp_exact.png'); fig('vdp_coef_error.png')")
code("rates_table('vdp')")
code("mdfile('selected_models_weak.md', section='vdp')")

md("""
## 5. Lorenz (reduced run)

**Reduced run, read the numbers accordingly:**
* **10** resample trajectories (the first 10 of the same 100), so each "% exact" moves in steps of 10%.
* **6** of the 20 Δt values: 0.0002, 0.0003, 0.001, 0.006, 0.02, 0.1.
* The MIOSR path is **capped at k = 12** (no extension). A rule that picks k = 12 is recorded as "hit cap" and counted as **not exact**.
* The strong-form numbers in the figures and tables are restricted to the same 10 trajectories and 6 Δt.
* The weighted-PASTIS row covariance uses a trapezoid pilot (Section 6).
""")
code("fig('lorenz_exact.png'); fig('lorenz_coef_error.png')")
code("rates_table('lorenz', dts=[0.0002, 0.0003, 0.001, 0.006, 0.02, 0.1])")
code("""
w = pd.read_csv(f'{W}/lorenz_rates.csv')
t = w[w.rule.isin(['PASTIS_h', 'PASTIS_w'])].pivot_table(index=['target', 'method', 'dt'], columns='rule',
                                                       values=['exact', 'missing', 'hit_cap'])
print('Lorenz weak form, % of the 10 resamples (hit cap = k_hat = 12, counted as not exact):')
display(t.round(0))
""")
md(text("lorenz_text.md", "*(Lorenz interpretation is written after the run finishes)*"))
code("mdfile('selected_models_weak.md', section='lorenz')")

md("## 6. Calibration of the weighted-PASTIS row covariance")
md("""
Weighted PASTIS needs the row covariance C to be right in absolute terms, because it has no free scale. Two tables follow.
* `calibration_weighted.md` (made Oct 25 with the WF2 pilot for all systems) reports *true / full*: the whitened residual per row of the true model, and of the full-library fit per degree of freedom. Both should be ≈ 1.
* `calibration_explained.md` recomputes *true* under (i) the pilot the run actually used, (ii) the WF2 pilot, and (iii) an oracle C from the true a and b. Under the oracle C it also subtracts the theory bias rows. The last column is the excess that the bias alone predicts.
""")
code("mdfile('calibration_weighted.md')")
code("""
c = pd.read_csv(f'{W}/calibration_explained.csv')
display(c.round(3).style.format({k: '{:.3g}' for k in ['true_run', 'true_wf2', 'true_oracle', 'oracle_minus_bias', 'pred_bias_excess']}, na_rep='–').hide(axis='index'))
""")
md(text("calibration_explained_text.md", "*(calibration explanation not available)*"))

md("""
## 7. Phase 3: is FD2 / Trap noisier than FD1 where the noise is already large?

This is a direct check of hypothesis A in the strong form (double well).
* For each estimator, the per-point diffusion target minus its true-model expectation, in bins of $x$.
* "var" is the per-point variance.
* "longrun" adds the correlation between neighbouring points (consecutive FD2 / Trap targets share an increment). That is what a sum over $n$, whether a strong normal equation or a weak row, actually sees.
""")
code("fig('phase3_noise.png')")
code("mdfile('phase3_noise_double_well.md')")

md("## 8. Timing")
code("mdfile('timing_weak.md')")
md(text("timing_note.md", ""))

md("""
## 9. A clearer figure and coefficient values

**Readable version of the crowded figure.**
* The main panel shows plain PASTIS, robust PASTIS and CV, each with its own colour and marker; the truth is the black dashed line.
* The other rules are in an appendix figure.

**Coefficient values, not just which terms.** Every selected-model table in this notebook gives the fitted value of each true term as mean ± sd over the resamples, next to the true value, plus the most frequent extra terms with their mean values. The weak-form tables are in Sections 3–5; the strong-form versions (CV, plain and robust PASTIS, from the Oct 13/19 fits) are below. Every system is in `results/weakform/selected_models_strong_coefs.md`.
""")
code("""
for s in ['double_well', 'vdp', 'lorenz']:
    fig(f'strong_k_vs_dt_{s}.png')
for s in ['double_well', 'vdp', 'lorenz']:
    fig(f'strong_k_vs_dt_{s}_appendix.png')
""")
code("mdfile('selected_models_strong_coefs.md', section='double_well — diff')")
code("mdfile('selected_models_strong_coefs.md', section='vdp — diff')")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ep = ExecutePreprocessor(timeout=1200, kernel_name="python3", allow_errors=True)
ep.preprocess(nb, {"metadata": {"path": HERE}})
errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
with open(NB, "w") as f:
    nbf.write(nb, f)
print(f"wrote {NB}; {len(errs)} cells with errors")
