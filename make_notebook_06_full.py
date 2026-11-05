"""Build 06_project_summary_full.ipynb: the full (long) summary of the whole project


Every number in the notebook is read or computed here from a results file. Nothing is
re-run. Figures: reused where clear, new simple ones go to figures/summary/.
    .venv-miosr/bin/python make_notebook_06_full.py
"""
import base64, contextlib, io, json, os, re, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, 'src'), ROOT]
from systems import SYSTEMS, term_names              # noqa: E402
from truth import true_drift, true_diffusion         # noqa: E402
from make_tables_pastis import col_names             # noqa: E402

R = lambda *p: os.path.join(ROOT, 'results', *p)
FIG = os.path.join(ROOT, 'figures', 'summary')
os.makedirs(FIG, exist_ok=True)
N = {}                                                # every number shown, by name
SYS = ['double_well', 'vdp', 'lorenz']
NICE = {'double_well': 'Double well', 'vdp': 'Van der Pol', 'lorenz': 'Lorenz'}


def pct(x, d=0):
    return f'{x:.{d}f}'


def pe(x):
    """relative error (fraction) -> 'a.bc%' with sensible digits"""
    v = 100 * x
    if v < 0.01:
        return f'{v:.1g}%'
    return f'{v:.2f}%' if v < 1 else (f'{v:.1f}%' if v < 100 else f'{v:.0f}%')


# ---------------------------------------------------------------------------
# load results
# ---------------------------------------------------------------------------
past = {s: pd.read_csv(R('pastis', f'{s}_rates.csv')) for s in SYS}            # exact: fraction
for d in past.values():
    d['exact'] *= 100
miosr = {s: pd.read_csv(R('miosr', f'full_{s}_pool1_rates.csv')) for s in ('double_well', 'vdp')}
for d in miosr.values():
    d['exact'] *= 100
weak = {s: pd.read_csv(R('weakform', f'{s}_rates.csv')) for s in SYS}         # exact: percent
wstrong = {s: pd.read_csv(R('weakform', f'{s}_strong_rates.csv')) for s in SYS}
errs = {s: pd.read_csv(R(f'{s}_errors.csv')) for s in SYS}
slopes = pd.read_csv(R('slopes.csv'))
timing = pd.read_csv(R('pastis', 'timing.csv'))
twk = pd.read_csv(R('weakform', 'timing_weak.csv'))
noise = pd.read_csv(R('weakform', 'phase3_noise_double_well.csv'))
fd1b = pd.read_csv(R('pastis', 'vdp_fd1_bias.csv'))
poly = pd.read_csv(R('lorenz_fix', 'poly_check.csv'))
stage1 = open(R('lorenz_fix', 'stage1_numbers.txt')).read()
grids = {s: json.load(open(R('weakform', f'grid_main_{s}.json'))) for s in SYS}
gwide = json.load(open(R('weakform', 'grid_wide_double_well.json')))


def avg_exact(df, col, flt, dtmax=0.01):
    q = df[df.dt <= dtmax + 1e-12]
    for k, v in flt.items():
        q = q[q[k] == v]
    assert len(q), (col, flt)
    return q.exact.mean()


def at_dt(df, flt, dt, col='err_med'):
    q = df[np.isclose(df.dt, dt)]
    for k, v in flt.items():
        q = q[q[k] == v]
    assert len(q) == 1, (flt, dt, len(q))
    return float(q[col].iloc[0])


# ---------------------------------------------------------------------------
# Section 1: systems
# ---------------------------------------------------------------------------
setup_rows = []
for s in SYS:
    c = SYSTEMS[s]
    dts = c.dts
    pc = c.drift_variants[c.primary]
    setup_rows.append(f'| {NICE[s]} | {c.d} | {c.h:g} | {c.T:g} | {len(dts)} values, {dts.min():g} to {dts.max():g} '
                      f'| {len(pc)} | {len(c.diff_E)}{" (sin)" if c.diff_sin else ""} |')
N['n_res_lorenz_weak'] = int(weak['lorenz'].n.max())
N['n_res'] = int(weak['double_well'].n.max())

truth_rows = []
for s in SYS:
    c = SYSTEMS[s]
    pc = c.drift_variants[c.primary]
    Q = true_diffusion(s, c.diff_E, c.pairs)
    qn = term_names(c.diff_E, sin=c.diff_sin)
    for j, name in enumerate(col_names(s, 'diff')):
        nz = np.flatnonzero(Q[:, j])
        if not nz.size:
            continue
        terms = ' + '.join(f'{Q[i, j]:g}·{qn[i]}' if qn[i] != '1' else f'{Q[i, j]:g}' for i in nz)
        truth_rows.append(f'| {NICE[s]} | {name} | {terms.replace("+ -", "− ")} |')

# ---------------------------------------------------------------------------
# Section 2: reproduction
# ---------------------------------------------------------------------------
def slope(system, target, variant, meth):
    q = slopes[(slopes.system == system) & (slopes.target == target) & (slopes.variant == variant) & (slopes.method == meth)]
    v = float(q.slope_window.iloc[0])
    return ('—' if np.isnan(v) else f'{v:.2f}'), q.window.iloc[0]


slope_rows = []
for system, target, variant, lab in [('double_well', 'drift', 'main', 'Double well drift'),
                                     ('double_well', 'diffusion', 'main', 'Double well diffusion'),
                                     ('vdp', 'drift', 'main', 'Van der Pol drift'),
                                     ('vdp', 'diffusion', 'lam_div10', 'Van der Pol diffusion*'),
                                     ('lorenz', 'drift', 'deg4', 'Lorenz drift'),
                                     ('lorenz', 'diffusion', 'main', 'Lorenz diffusion')]:
    cells, win = [], None
    for m in ('FD1', 'DS', 'FD2', 'Trap'):
        if target == 'drift' and m == 'DS':
            cells.append('·')
            continue
        v, win = slope(system, target, variant, m)
        cells.append(v)
    slope_rows.append(f'| {lab} | {win} | ' + ' | '.join(cells) + ' |')


def errm(system, target, variant, meth):
    q = errs[system]
    q = q[(q.target == target) & (q.variant == variant) & (q.method == meth)]
    return float(q.sort_values('dt').Err_m.iloc[0])


N['vdp_lam_paper_err'] = pe(errm('vdp', 'diffusion', 'main', 'Trap'))
N['vdp_lam10_err'] = pe(errm('vdp', 'diffusion', 'lam_div10', 'Trap'))
N['dw_drift_fd1'] = pe(errm('double_well', 'drift', 'main', 'FD1'))
N['dw_drift_fd2'] = pe(errm('double_well', 'drift', 'main', 'FD2'))
N['dw_drift_trap'] = pe(errm('double_well', 'drift', 'main', 'Trap'))
vt = SYSTEMS['vdp']
Qv = true_diffusion('vdp', vt.diff_E, vt.pairs)
small = sorted({abs(v) for v in Qv[Qv != 0]})[:2]
N['vdp_small'] = ' and '.join(f'{v:g}' for v in small)
N['vdp_lam'] = f'{vt.lam_diff:g}'

# figure: reproduction (Err_m vs dt), new and simple
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
cols = {'FD1': '#d62728', 'DS': '#9467bd', 'FD2': '#ff7f0e', 'Trap': '#2ca02c'}
for ax, (s, tgt, var, meths, title) in zip(axes, [
        ('vdp', 'drift', 'main', ('FD1', 'FD2', 'Trap'), 'Van der Pol drift'),
        ('lorenz', 'diffusion', 'main', ('FD1', 'DS', 'FD2', 'Trap'), 'Lorenz diffusion')]):
    q = errs[s]
    for m in meths:
        z = q[(q.target == tgt) & (q.variant == var) & (q.method == m)].sort_values('dt')
        ax.plot(z.dt, z.Err_m, 'o-', ms=3.5, lw=1.6, color=cols[m], label=m)
    z = q[(q.target == tgt) & (q.variant == var) & (q.method == meths[0])].sort_values('dt')
    x0, y0 = z.dt.iloc[-1], z.Err_m.iloc[-1]
    xx = np.array([z.dt.min(), x0])
    ax.plot(xx, y0 * (xx / x0), 'k--', lw=0.8, label='slope 1')
    z2 = q[(q.target == tgt) & (q.variant == var) & (q.method == 'Trap')].sort_values('dt')
    x2, y2 = z2.dt.iloc[-1], z2.Err_m.iloc[-1]
    xs = np.array([x2 / 10, x2])                      # one decade only, through the last Trap point
    ax.plot(xs, 0.5 * y2 * (xs / x2) ** 2, 'k:', lw=1.0, label='slope 2')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('dt'); ax.set_title(title, fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('error of the average estimate (Err_m)')
axes[0].legend(frameon=False, fontsize=8); axes[1].legend(frameon=False, fontsize=8)
fig.suptitle('Reproduction of Wanner & Mezić: 1000 trajectories, STLSQ as in the paper', fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'reproduction_order.png'))
plt.close(fig)

# ---------------------------------------------------------------------------
# Section 3: STLSQ -> MIOSR
# ---------------------------------------------------------------------------
dwm, vdm = miosr['double_well'], miosr['vdp']
for m in ('FD2', 'Trap'):
    for sv in ('STLSQ', 'MIOSR'):
        N[f'dw_drift_{m}_{sv}'] = pct(avg_exact(dwm, 'exact', dict(solver=sv, target='drift', method=m)))
fdt = {s: float(SYSTEMS[s].dts.min()) for s in SYS}
for sv in ('STLSQ', 'MIOSR'):
    N[f'vdp_diff_trap_err_{sv}'] = pe(at_dt(vdm, dict(solver=sv, target='diff', method='Trap'), fdt['vdp']))
    N[f'vdp_diff_trap_miss_{sv}'] = pct(at_dt(vdm, dict(solver=sv, target='diff', method='Trap'), fdt['vdp'], 'missing') * 100)
    N[f'dw_drift_trap_err_{sv}'] = pe(at_dt(dwm, dict(solver=sv, target='drift', method='Trap'), fdt['double_well']))
    N[f'dw_drift_trap_extra_{sv}'] = pct(at_dt(dwm, dict(solver=sv, target='drift', method='Trap'), fdt['double_well'], 'extra') * 100)

# ---------------------------------------------------------------------------
# Section 4: choosing k
# ---------------------------------------------------------------------------
sel_rows = []
for s in SYS:
    for tgt, meths in (('drift', ('FD1', 'FD2', 'Trap')), ('diff', ('FD1', 'FD2', 'DS', 'Trap'))):
        for m in meths:
            vals = []
            for rule in ('CV', 'PASTIS', 'PASTIS_rob'):
                if rule not in set(past[s].solver):
                    vals.append('—')
                else:
                    vals.append(pct(avg_exact(past[s], 'exact', dict(solver=rule, target=tgt, method=m))))
            sel_rows.append(f'| {NICE[s]} | {"drift" if tgt == "drift" else "diffusion"} | {m} | ' + ' | '.join(vals) + ' |')
# coefficient error at finest dt, DW diffusion Trap, per rule
for rule in ('CV', 'PASTIS', 'PASTIS_rob'):
    N[f'dw_trap_err_{rule}'] = pe(at_dt(past['double_well'], dict(solver=rule, target='diff', method='Trap'), fdt['double_well']))


def tcpu(system, rule_prefix):
    q = timing[(timing.system == system) & timing.rule.str.startswith(rule_prefix)]
    return float(q.cpu_s_per_resample.iloc[0])


for s in ('double_well', 'vdp'):
    N[f't_cv_{s}'] = f'{tcpu(s, "CV"):.0f}'
    N[f't_pastis_{s}'] = f'{tcpu(s, "PASTIS only"):.0f}'
    N[f't_ratio_{s}'] = f'{tcpu(s, "CV") / tcpu(s, "PASTIS only"):.1f}'
N['t_pastis_lorenz'] = f'{tcpu("lorenz", "PASTIS only"):.0f}'

# uneven noise in the double well: FD1 per-point variance, bin at x = 3 vs x = 0, finest dt
z = noise[(noise.estimator == 'FD1') & np.isclose(noise.dt, 0.002)]
v3 = float(z[np.isclose(z.x_mid, 3.0)]['var'].iloc[0]); v0 = float(z[np.isclose(z.x_mid, 0.0)]['var'].iloc[0])
N['noise_ratio'] = f'{v3 / v0:.0f}'
N['noise_v3'], N['noise_v0'] = f'{v3:.1f}', f'{v0:.2f}'

# FD1 bias example, VdP Σ21 at dt = 0.006
for term in ('x1x2', 'x2²'):
    q = fd1b[(fd1b.target == 'diff') & (fd1b.column == 'Σ21') & (fd1b.term == term) & np.isclose(fd1b.dt, 0.006)]
    assert len(q) == 1, term
    N[f'fd1_{term}_pred'] = f'{q.pred1.iloc[0]:+.5f}'
    N[f'fd1_{term}_fit'] = f'{q.pastis_mean_sel.iloc[0]:+.5f}'
    N[f'fd1_{term}_freq'] = pct(100 * q.pastis_freq.iloc[0])

# ---------------------------------------------------------------------------
# Section 5: weak form
# ---------------------------------------------------------------------------
dwW, dwS = weak['double_well'], wstrong['double_well']
ab = {}
for sm, wm in (('FD1', 'WF1'), ('FD2', 'WF2'), ('Trap', 'WTr')):
    ab[sm] = [avg_exact(dwS, 'exact', dict(rule='PASTIS', target='diff', method=sm)),
              avg_exact(dwS, 'exact', dict(rule='PASTIS_rob', target='diff', method=sm)),
              avg_exact(dwW, 'exact', dict(variant='main', rule='PASTIS_h', target='diff', method=wm)),
              avg_exact(dwW, 'exact', dict(variant='main', rule='PASTIS_w', target='diff', method=wm))]
ab_rows = [f'| {sm} / {wm} | ' + ' | '.join(pct(v) for v in ab[sm]) + ' |'
           for sm, wm in (('FD1', 'WF1'), ('FD2', 'WF2'), ('Trap', 'WTr'))]
N['ab_trap_strong_plain'], N['ab_trap_weak_h'] = pct(ab['Trap'][0]), pct(ab['Trap'][2])
N['wide_wtr_h'] = pct(avg_exact(dwW, 'exact', dict(variant='wide', rule='PASTIS_h', target='diff', method='WTr')))
N['wide_lo'], N['wide_hi'] = f'{gwide["info"]["lo"][0]:.2f}', f'{gwide["info"]["hi"][0]:.2f}'
N['main_lo'], N['main_hi'] = f'{grids["double_well"]["info"]["lo"][0]:.2f}', f'{grids["double_well"]["info"]["hi"][0]:.2f}'

# bar figure (computed, replaces the hand-typed Oct 28 one)
groups = ['FD1 / WF1', 'FD2 / WF2', 'Trap / WTr']
labs = ['strong, no weighting', 'strong, weighted', 'weak, no weighting', 'weak, weighted']
colors = ['#c9c9c9', '#7f7f7f', '#9ecae1', '#2171b5']
fig, ax = plt.subplots(figsize=(8, 4.0), dpi=150)
x = np.arange(3); w = 0.2
for i, lab in enumerate(labs):
    vals = [ab[g][i] for g in ('FD1', 'FD2', 'Trap')]
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=colors[i])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=11)
ax.set_ylim(0, 115); ax.set_ylabel('% exact (avg over dt ≤ 0.01)')
ax.set_title('Double-well diffusion: how often the exact true model is picked')
ax.legend(frameon=False, fontsize=9, ncol=2, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'double_well_2x2.png')); plt.close(fig)

tw_rows = []
for s in SYS:
    for tgt in ('drift', 'diff'):
        se = avg_exact(wstrong[s], 'exact', dict(rule='PASTIS_rob', target=tgt, method='Trap'))
        we = avg_exact(weak[s], 'exact', dict(variant='main', rule='PASTIS_w', target=tgt, method='WTr'))
        f = float(weak[s].dt.min())
        ser = at_dt(wstrong[s], dict(rule='PASTIS_rob', target=tgt, method='Trap'), f)
        wer = at_dt(weak[s], dict(variant='main', rule='PASTIS_w', target=tgt, method='WTr'), f)
        tw_rows.append(f'| {NICE[s]} | {"drift" if tgt == "drift" else "diffusion"} | {pct(se)} | {pct(we)} | '
                       f'{f:g} | {pe(ser)} | {pe(wer)} |')
        if s == 'lorenz' and tgt == 'diff':
            N['lor_weak_pipe_err'] = pe(wer)
            N['lor_weak_pipe_exact'] = pct(we)
N['K'] = {s: grids[s]['info']['K'] for s in SYS}
N['lor_w'] = ' / '.join(f'{v:.1f}' for v in grids['lorenz']['grid']['widths'])

# ---------------------------------------------------------------------------
# Section 6: Lorenz (all medians over the 10 cached trajectories)
# ---------------------------------------------------------------------------
P = {(r.family, r.dt): r for r in poly.itertuples()}
assert set(poly.n_traj) == {10}
SH = ['Σ11', 'Σ22', 'Σ33']


def tri(fam, dt):
    r = P[(fam, dt)]
    return ' / '.join(pe(getattr(r, f'err_{c}')) for c in SH)


lor_rows = []
for fam, lab in (('strong', 'strong form (reference)'), ('box_6', 'bumps 6³ (as used in the main run)'),
                 ('poly_6_1', 'bumps 6³ × Legendre, order 1'), ('poly_6_2', 'bumps 6³ × Legendre, order 2'),
                 ('box_12', 'bumps 12³ (finer grid)')):
    lor_rows.append(f'| {lab} | {int(P[(fam, 0.001)].K)} | {tri(fam, 0.001)} | {tri(fam, 0.006)} |')


def s1(pattern):
    m = re.search(pattern, stage1)
    assert m, pattern
    return m.groups()


g6 = s1(r'dt=0\.001 box_6\s+GLS C_h\s+([\d.]+) / ([\d.]+) / [\d.]+ / ([\d.]+)')
g12 = s1(r'dt=0\.001 box_12\s+GLS C_h\s+([\d.]+) / ([\d.]+) / [\d.]+ / ([\d.]+)')
N['gls6'] = ' / '.join(f'{v}%' for v in g6)
N['gls12'] = ' / '.join(f'{v}%' for v in g12)
nf = s1(r'dt=0\.001 box_6\s+left-point 2Σ\(X_n\)\s+([\d.]+) / ([\d.]+) / [\d.]+ / ([\d.]+)')
N['noisefree6'] = ' / '.join(f'{v}%' for v in nf)
cs = s1(r'Σ11 box_6 .*?\n.*?\n\s+cos\(col "1", col X\):\s+s2 [\d.]+, s1\^2 ([\d.]+), s2\^2 ([\d.]+)')
N['cos6'] = cs[1]
cst = s1(r'Σ11 strong .*?\n.*?\n\s+cos\(col "1", col X\):\s+s2 [\d.]+, s1\^2 ([\d.]+), s2\^2 ([\d.]+)')
N['cos_strong'] = cst[1]
N['strong001'] = tri('strong', 0.001)
N['box6_001'] = tri('box_6', 0.001)
N['poly1_001'], N['poly2_001'] = tri('poly_6_1', 0.001), tri('poly_6_2', 0.001)
N['box6_006'], N['poly2_006'] = tri('box_6', 0.006), tri('poly_6_2', 0.006)
wl = np.array(grids['lorenz']['grid']['widths'])
att = np.exp(-(2 * wl) ** 2 / 2)                      # Gaussian of std w damps frequency k by exp(-k^2 w^2 / 2)
N['att2'] = f'$10^{{{int(np.floor(np.log10(att.max())))}}}$'
w12 = json.load(open(R('lorenz_fix', 'grids', 'box12.json')))
w12 = np.array(w12['widths'] if 'widths' in w12 else w12['grid']['widths'])
N['lor_w12'] = ' / '.join(f'{v:.1f}' for v in w12)

# ---------------------------------------------------------------------------
# small code cell, executed here so the notebook shows its output without re-running
# ---------------------------------------------------------------------------
CODE1 = """import pandas as pd
# % exact for double-well diffusion (Trap / WTr), averaged over dt <= 0.01
s = pd.read_csv('results/weakform/double_well_strong_rates.csv')
w = pd.read_csv('results/weakform/double_well_rates.csv')
s, w = s[s.dt <= 0.01], w[(w.dt <= 0.01) & (w.variant == 'main')]
print('strong, no weighting:', s[(s.rule == 'PASTIS') & (s.method == 'Trap') & (s.target == 'diff')].exact.mean())
print('weak,   no weighting:', w[(w.rule == 'PASTIS_h') & (w.method == 'WTr') & (w.target == 'diff')].exact.mean())"""
buf = io.StringIO()
cwd = os.getcwd(); os.chdir(ROOT)
with contextlib.redirect_stdout(buf):
    exec(CODE1, {})
os.chdir(cwd)
OUT1 = buf.getvalue()

CODE2 = """import numpy as np
def true_support_ls(A, B, c_true):
    \"\"\"Fit only the true terms of each column by least squares; relative error per column.
    A: rows x terms (test functions applied to the dictionary), B: rows x columns.\"\"\"
    err = []
    for j in range(c_true.shape[1]):
        s = np.flatnonzero(c_true[:, j])
        c = np.zeros(len(c_true)); c[s] = np.linalg.lstsq(A[:, s], B[:, j], rcond=None)[0]
        err.append(np.linalg.norm(c - c_true[:, j]) / np.linalg.norm(c_true[:, j]))
    return np.array(err)"""

# ---------------------------------------------------------------------------
# notebook cells
# ---------------------------------------------------------------------------
def fill(t):
    def rep(m):
        k = m.group(1)
        if '.' in k:
            a, b = k.split('.')
            return str(N[a][b])
        return str(N[k])
    return re.sub(r'<<([\w.^*]+)>>', rep, t)


def img(name):
    return base64.b64encode(open(os.path.join(ROOT, name), 'rb').read()).decode()


def md(text, att=None):
    c = {'cell_type': 'markdown', 'metadata': {}, 'source': fill(text).strip('\n').splitlines(keepends=True)}
    if att:
        c['attachments'] = {os.path.basename(p): {'image/png': img(p)} for p in att}
    return c


def code(src, out=None):
    c = {'cell_type': 'code', 'execution_count': 1 if out is not None else None, 'metadata': {},
         'source': src.splitlines(keepends=True), 'outputs': []}
    if out is not None:
        c['outputs'] = [{'name': 'stdout', 'output_type': 'stream', 'text': out.splitlines(keepends=True)}]
    return c


cells = []
cells.append(md(r"""
# Learning drift and diffusion of SDEs by sparse regression: summary so far

The notebook reads on its own. All numbers come from saved result files; nothing needs to be re-run.

## 0. Summary

- **Goal.** Learn the drift and the diffusion of an SDE from one sampled trajectory, by sparse regression over a dictionary of candidate terms. The long-term goal is to stay accurate when the sampling step $\Delta t$ is coarse.
- **Starting point.** We reproduced Wanner & Mezić (arXiv 2306.17814) at full scale. Their main claim holds: first-order estimators have error proportional to $\Delta t$, and second-order ones do better. We also found a few mismatches in the paper.
- **Solver and number of terms.** Replacing thresholding (STLSQ) by exact best-subset selection (MIOSR) removed most odd results. Choosing the number of terms with PASTIS, an information criterion, is cheaper than cross-validation and as good or better, once each data point is weighted by its own noise level (our "robust PASTIS").
- **Weak form.** Following Eshwar & Honnavar (arXiv 2603.20904), we weight the regression with Gaussian bumps in state space. It handles the uneven noise of the double well without any noise estimate (Trap / WTr, no weighting: <<ab_trap_strong_plain>>% → <<ab_trap_weak_h>>% exact). On the other problems it matches the strong form.
- **One failure.** Lorenz diffusion: the bumps are wide and blur the sine terms of the dictionary, so even when only the true terms are fitted the errors are <<box6_001>> (Σ11 / Σ22 / Σ33), against <<strong001>> for the strong form. Bump × polynomial test functions do not fix it.
- **Open questions.** A weak form in time (as in SPIDER), the bias claim of Eshwar & Honnavar, the choice of test functions for Lorenz-type dictionaries, and the move to coarse $\Delta t$.
"""))

cells.append(md(r"""
## 1. The problem

An **SDE** (stochastic differential equation) describes a state $X_t$ that moves by a deterministic part plus random noise:

$$dX = b(X)\,dt + \sigma(X)\,dW .$$

- $b$ is the **drift**: the average direction of motion.
- $\sigma$ sets the size of the noise. $W$ is Brownian motion.
- We learn the **diffusion** $\Sigma = \tfrac12 \sigma\sigma^\top$, because it is what the data measure directly. It is a symmetric matrix, so we fit each pair $\Sigma_{ij}$ with $i \ge j$.

**Data.** One long trajectory, sampled every $\Delta t$.

**Method.** Each component of $b$ and each $\Sigma_{ij}$ is written as a sum of candidate terms from a **dictionary** $\theta(x)$ (for example $1, x, x^2, \dots$). We look for a **sparse** coefficient vector $c$, with only a few non-zero entries, so that $b_i(x) \approx \theta(x)^\top c$. This is the SINDy idea (sparse identification of nonlinear dynamics) applied to SDEs.

**Test systems** (the three from Wanner & Mezić, Sec. 7):

- **Double well:** $dX = (0.5X - X^3)\,dt + (1 + X^2/4)\,dW$. The noise grows fast away from 0.
- **Van der Pol:** $dX_1 = X_2\,dt + \tfrac12(1 + 0.3X_2)\,dW_1$, $\;dX_2 = \big((1 - X_1^2)X_2 - X_1\big)dt + \tfrac12(0.5 + 0.2X_1)\,dW_2$.
- **Lorenz:** the usual Lorenz drift (10, 28, 8/3), with noise matrix $\sigma = \begin{pmatrix} 1+\sin x_2 & 0 & \sin x_1 \\ 0 & 1+\sin x_3 & 0 \\ \sin x_1 & 0 & 1-\sin x_2 \end{pmatrix}$.

True non-zero diffusion terms (Σ = ½σσᵀ; zero pairs omitted):

| system | pair | true terms |
|---|---|---|
""" + '\n'.join(truth_rows) + r"""

Run settings:

| system | dimension | simulation step $h$ | length $T$ | sampling steps $\Delta t$ | drift dictionary | diffusion dictionary |
|---|---|---|---|---|---|---|
""" + '\n'.join(setup_rows) + r"""

- Dictionaries: all monomials up to degree 14 (double well), 6 (Van der Pol) and 4 (Lorenz drift). The Lorenz diffusion dictionary uses monomials of $\sin x_i$ up to degree 4.
- For each system, 1000 trajectories were simulated (Euler–Maruyama, the simplest time-stepping scheme for SDEs, with step $h$). The tables below use **100 resamples**: 100 single trajectories, the same ones for every method. The Lorenz weak-form run used <<n_res_lorenz_weak>>.

**Two scores** are used throughout:
- **% exact**: the share of resamples where the selected terms are exactly the true terms (no extra, none missing, over the whole drift or the whole diffusion).
- **Coefficient error**: $\lVert \hat c - c \rVert / \lVert c \rVert$ over all coefficients of the drift (or the diffusion), median over resamples.
"""))

cells.append(md(r"""
## 2. Starting point: reproducing Wanner & Mezić

The paper builds the regression target from the sampled increments $\Delta X_n = X_{n+1} - X_n$. Four **estimators** (ways to build the target):

| name | drift target | diffusion target | order of accuracy |
|---|---|---|---|
| **FD1** (first-order difference) | $\Delta X_n/\Delta t$ | $\Delta X_n \Delta X_n^\top / (2\Delta t)$ | 1 |
| **FD2** (second-order difference) | combines one-step and two-step increments to cancel the $O(\Delta t)$ term | same idea for the squared increments | 2 |
| **DS** (drift-subtracted) | — | squared increment after removing $\Delta t\,\hat b(X_n)$ | 1, smaller constant |
| **Trap** (trapezoidal) | $\Delta X_n/\Delta t$ against the average $\tfrac12(\theta(X_n) + \theta(X_{n+1}))$ | squared increment after removing $\tfrac{\Delta t}{2}(\hat b(X_n) + \hat b(X_{n+1}))$ | 2 (drift) |

"Order $p$" means that the bias of the estimate shrinks like $\Delta t^p$. Exact formulas are in the appendix.

We reran the paper's Section 7 at full scale (1000 trajectories per system, the paper's settings and STLSQ thresholds). The error here is the paper's $\text{Err}_m$: the relative error of the **average** estimate over the 1000 trajectories, so it measures bias.

![reproduction_order.png](attachment:reproduction_order.png)

Measured slopes of $\log \text{Err}_m$ vs $\log \Delta t$ (inside a window where the bias is above the Monte Carlo noise floor, i.e. the error left over from averaging only 1000 trajectories):

| target | window | FD1 | DS | FD2 | Trap |
|---|---|---|---|---|---|
""" + '\n'.join(slope_rows) + r"""

\* With a threshold 10× smaller than printed (see below). "·" = not applicable.

**What holds.** First-order estimators have slope ≈ 1 everywhere. Second-order behaviour is visible, but only over about one decade of $\Delta t$. Below that, the error hits a floor set by the finite trajectory length, not by $\Delta t$.

**Mismatches we found in the paper.**
1. Van der Pol diffusion: the printed threshold <<vdp_lam>> is larger than two true coefficients (<<vdp_small>>), so thresholding always deletes them. Error at the finest $\Delta t$: <<vdp_lam_paper_err>> with the printed threshold, <<vdp_lam10_err>> with a 10× smaller one.
2. Double-well drift: FD2 and Trap are not better than FD1 at small $\Delta t$ ($\text{Err}_m$ FD1 <<dw_drift_fd1>>, FD2 <<dw_drift_fd2>>, Trap <<dw_drift_trap>>). The cause is spurious high-degree terms kept by thresholding (Section 3).
3. Lorenz drift: the text says degree 4, the listed terms go to degree 5. Degree 4 matches the paper's figures.
4. Small formula typos (eqs. 6.14 and 6.18), and the FD2 constant in Table 7.1 disagrees with Theorem 6.1. A unit test on an Ornstein–Uhlenbeck process agrees with the theorem.
""", att=['figures/summary/reproduction_order.png']))

cells.append(md(r"""
## 3. The solver: STLSQ → MIOSR

- **STLSQ** (sequentially thresholded least squares, used in the paper): fit by least squares, delete coefficients below a threshold $\lambda$, refit, repeat. The result depends strongly on $\lambda$.
- **MIOSR** (mixed-integer optimized sparse regression, in PySINDy): for a given number of terms $k$, it finds the **best subset** of exactly $k$ terms, solved to proven optimality by Gurobi. We set Gurobi's optimality gap to 0, because small true terms change the objective by less than the default gap.
- With MIOSR the question becomes: **which $k$?** (Section 4.)

Key before/after numbers (100 resamples, same data for both solvers):

| | STLSQ | MIOSR |
|---|---|---|
| Double-well drift, FD2, % exact (avg over $\Delta t \le 0.01$) | <<dw_drift_FD2_STLSQ>> | <<dw_drift_FD2_MIOSR>> |
| Double-well drift, Trap, % exact (avg over $\Delta t \le 0.01$) | <<dw_drift_Trap_STLSQ>> | <<dw_drift_Trap_MIOSR>> |
| Double-well drift, Trap, % with an extra term, finest $\Delta t$ | <<dw_drift_trap_extra_STLSQ>> | <<dw_drift_trap_extra_MIOSR>> |
| Double-well drift, Trap, coefficient error, finest $\Delta t$ | <<dw_drift_trap_err_STLSQ>> | <<dw_drift_trap_err_MIOSR>> |
| Van der Pol diffusion, Trap, % with a missing term, finest $\Delta t$ | <<vdp_diff_trap_miss_STLSQ>> | <<vdp_diff_trap_miss_MIOSR>> |
| Van der Pol diffusion, Trap, coefficient error, finest $\Delta t$ | <<vdp_diff_trap_err_STLSQ>> | <<vdp_diff_trap_err_MIOSR>> |

In this table MIOSR chooses $k$ by cross-validation. With MIOSR the estimators separate in the order the paper predicts (Trap best, FD1 worst).
"""))

cells.append(md(r"""
## 4. Choosing the number of terms: CV → PASTIS → robust PASTIS

MIOSR gives the best model for each $k = 0, 1, \dots, 12$ (the **path**). A rule then picks one $k$.

- **CV** (cross-validation): split the trajectory into 5 time blocks, fit on 4, score on the 5th, and take the smallest $k$ within one standard error of the best. Slow, and it still adds small spurious terms.
- **PASTIS** (Gerardos & Ronceray, PRL 2025): an information criterion. Pick $k$ to maximise (log-likelihood gain) − $k \log(n_0/p)$, where $n_0$ is the library size and $p = 0.001$ is the accepted chance of keeping a false term. It assumes the noise has the **same size at every data point**.
- **Robust PASTIS** (our addition): the same rule, but each data point is weighted by its own noise variance, estimated from a rough pilot fit. The path and the coefficients do not change; only the score that picks $k$ changes. Weighting by the noise level is standard (generalised least squares). We have not checked whether this combination was used before, and we do not present it as a new method.

% exact, averaged over $\Delta t \le 0.01$, 100 resamples (no CV run exists for Lorenz):

| system | target | estimator | CV | PASTIS | robust PASTIS |
|---|---|---|---|---|---|
""" + '\n'.join(sel_rows) + r"""

**Why the double well needs the weighting.** The double-well noise is very uneven. The per-point variance of the FD1 diffusion target is <<noise_v3>> near $x = 3$ against <<noise_v0>> near $x = 0$, about <<noise_ratio>>× larger. The dictionary goes up to $x^{14}$, so a few very noisy tail points can make a high power look useful. Plain PASTIS then keeps several such terms. Robust PASTIS gives those points less weight and drops them. Coefficient error (double-well diffusion, Trap, finest $\Delta t$): CV <<dw_trap_err_CV>>, PASTIS <<dw_trap_err_PASTIS>>, robust PASTIS <<dw_trap_err_PASTIS_rob>>.

**FD1 is never exact for diffusion, and that is correct.** The FD1 target has a bias of order $\Delta t$ that contains real dictionary terms, and the rules detect them. These extra terms are predictable. Example, Van der Pol $\Sigma_{21}$ at $\Delta t = 0.006$: the $x_1x_2$ term is fitted at <<fd1_x1x2_fit>> against <<fd1_x1x2_pred>> predicted by the first-order bias formula.

**Cost.** CPU time per resample, all estimators and $\Delta t$: double well CV <<t_cv_double_well>> s vs PASTIS <<t_pastis_double_well>> s (<<t_ratio_double_well>>× faster); Van der Pol <<t_cv_vdp>> s vs <<t_pastis_vdp>> s (<<t_ratio_vdp>>×). This made the first full Lorenz run possible (<<t_pastis_lorenz>> s per resample with PASTIS).
"""))

cells.append(md(r"""
## 5. The weak form

**What it is here.** We follow Eshwar & Honnavar (arXiv 2603.20904). In the strong form, least squares solves

$$\sum_n \theta(X_n)\, y_n = \sum_n \theta(X_n)\,\theta(X_n)^\top c ,$$

where $y_n$ is the target of one of the four estimators. The weak form replaces the weights $\theta(X_n)$ by **Gaussian bumps** $K_j$ placed on a grid in state space:

$$\sum_n K_j(X_n)\, y_n = \sum_n K_j(X_n)\,\theta(X_n)^\top c, \qquad j = 1,\dots,K .$$

- Each bump gives one equation: a local average of the data near the bump centre. $K$ = <<K.double_well>> (double well), <<K.vdp>> (Van der Pol), <<K.lorenz>> (Lorenz). Bump width = grid spacing.
- Each bump is evaluated at the start of the step, $X_n$, so it does not depend on the noise in that step.
- **The target $y_n$ is still the finite difference** (FD1, FD2, DS or Trap). The weak versions are called WF1, WF2, WDS, WTr.
- Drift and diffusion are fitted separately, as in the paper.
- Term selection: the same MIOSR path and PASTIS. "No weighting" (PASTIS_h) assumes equal noise at every data point, like plain PASTIS. "Weighted" (PASTIS_w) uses a pilot noise estimate, like robust PASTIS.
- Check: replacing the bumps by $\theta$ reproduces the strong form to round-off.

**What it is not.** This is not the SPIDER-style weak form. There are no test functions in time and no integration by parts, so the time derivative is not removed. The weak form here only changes how the data points are weighted in state space. So it cannot, by itself, remove the $O(\Delta t)$ bias of the target.

### 5a. Double-well diffusion: strong vs weak, with and without weighting

% exact, averaged over $\Delta t \le 0.01$, 100 resamples:

| estimator | strong, no weighting | strong, weighted | weak, no weighting | weak, weighted |
|---|---|---|---|---|
""" + '\n'.join(ab_rows) + r"""

![double_well_2x2.png](attachment:double_well_2x2.png)

- With no weighting at all, the weak form picks the right model most of the time, while the strong form almost never does. So the tail data are usable. The problem was the strong form's sensitivity to uneven noise.
- It is not the order of the difference formula: FD1 fails as badly as FD2.
- Caution: the main bump grid covers only $[<<main_lo>>, <<main_hi>>]$ (1st to 99th percentile), so the far tail gets little weight. A wider grid ($[<<wide_lo>>, <<wide_hi>>]$) gives a similar result (WTr, no weighting: <<wide_wtr_h>>%).

### 5b. All three systems, Trap vs WTr (both weighted)

% exact averaged over $\Delta t \le 0.01$; coefficient error at the finest $\Delta t$:

| system | target | strong % exact | weak % exact | finest $\Delta t$ | strong error | weak error |
|---|---|---|---|---|---|---|
""" + '\n'.join(tw_rows) + r"""

Lorenz uses <<n_res_lorenz_weak>> resamples for both forms, so its percentages move in steps of 10.

### 5c. Each $\Delta t$ separately (diffusion, Trap / WTr)

![diffusion_exact_per_dt.png](attachment:diffusion_exact_per_dt.png)

- Fine $\Delta t$ (left of the dotted line): the weak form matches or beats the strong form, except Lorenz.
- Coarse $\Delta t$: all versions drop. The weak form does not fix the $\Delta t$ bias, because the target is still the finite difference.
- The double-well "strong, no weighting" peak near $\Delta t = 0.15$ is probably luck: the estimator bias moves the $x^4$ coefficient through the right value there. The coefficient error there is large.

**Message.** The weak form handles uneven noise without needing a noise estimate. Elsewhere it matches the strong form.
""", att=['figures/summary/double_well_2x2.png', 'figures/summary/diffusion_exact_per_dt.png']))

cells.append(md(r"""
## 6. Lorenz diffusion: the one failure

**What fails.** In the full run, weak-form Lorenz diffusion is never exact (<<lor_weak_pipe_exact>>%), and the coefficient error at the finest $\Delta t$ is <<lor_weak_pipe_err>> (this includes wrongly selected terms). Lorenz drift is fine.

**Clean check.** To separate the test functions from the selection step, we fit **only the true terms** by least squares (WTr, true drift given) on 10 trajectories. All numbers are **medians over the 10 trajectories**. Relative error for $\Sigma_{11}$ / $\Sigma_{22}$ / $\Sigma_{33}$:

| test functions | equations $K$ | $\Delta t = 0.001$ | $\Delta t = 0.006$ |
|---|---|---|---|
""" + '\n'.join(lor_rows) + r"""

Here the strong reference is fitted the same way as the weak rows (plain least squares on the equations, true terms only), so it is slightly worse than the strong form in the full run.

**What was tried.**
- **Bump × Legendre polynomials**: each bump is also multiplied by $u_i$ (order 1) and by $P_2(u_i)$ (order 2), where $u_i$ is the distance from the bump centre in units of its width. This helps only a little: <<box6_001>> → <<poly1_001>> (order 1) → <<poly2_001>> (order 2) at $\Delta t = 0.001$.
- **Finer grids** (12³ bumps, widths <<lor_w12>>) help more, but the error is still far above the strong form.

**Diagnosis.**
- The bumps on the 6³ grid are wide (widths <<lor_w>>). The dictionary has $\sin^2 x_i = \tfrac12 - \tfrac12\cos 2x_i$, which repeats every $\pi$. A Gaussian bump damps that frequency by a factor of at most <<att2>>, so inside a bump $\sin^2$ looks like the constant ½.
- The constant column and the $\sin^2$ columns therefore become almost identical: cosine similarity <<cos6>> (strong form: <<cos_strong>>). The fit can only separate them through small random detail, and the noise is amplified.
- The equations themselves are fine: with a noise-free target the same bumps give <<noisefree6>> error.
- Multiplying a bump by a polynomial cannot undo the blur: it does not bring back the damped frequency.

**A preliminary observation, not a solution.** The run fits the weak equations by plain least squares. If they are instead weighted by their noise covariance (GLS; with these weights it is the same as two-stage least squares with the bumps as instruments), the true-support error at $\Delta t = 0.001$ drops to <<gls6>> on 6³ and <<gls12>> on 12³, against <<strong001>> for the strong form. This is one quick check and has not been run through term selection.
"""))

cells.append(md(r"""
## 7. Open questions

**(a) A weak form in time.** Test functions in time with integration by parts (as in SPIDER) remove the time derivative from the drift equation, so the drift should work. Can the diffusion part, which is built from squared increments, be handled in the same way?

**(b) The bias claim.** Eshwar & Honnavar (Sec. 3.3, Theorem 2) state that temporal test functions give a biased estimate for SDEs, because the regressor and the noise share the same Brownian increments inside a window. Is that a real obstacle, or can it be avoided (for example by evaluating the regressor at the start of each step)?

**(c) Lorenz-type dictionaries.** Which direction is best: test functions matched to the dictionary (bump × sin / cos), finer grids with GLS, or something else?

**(d) Coarse $\Delta t$.** This was the original goal. At coarse $\Delta t$ every method here is limited by the bias of the finite-difference target. What is the right first step: a time-domain weak form, higher-order targets, or a different formulation?

**(e) The number of bumps.** How much should the result depend on the bump count and width? The double well was not sensitive; Lorenz was very sensitive.
"""))

# appendix
appx_t = []
for s in ('double_well', 'vdp'):
    q = twk[twk.system == s].set_index('form')
    path = 'full path to k = 12' if s == 'double_well' else 'path stopped early'
    sfit = tcpu(s, 'path') if s == 'double_well' else tcpu(s, 'PASTIS only')
    appx_t.append(f'| {NICE[s]} | {path} | {q.loc["strong", "sums_or_rows_s"]:.0f} | {sfit:.0f} | '
                  f'{q.loc["weak", "sums_or_rows_s"]:.0f} | {q.loc["weak", "fit_s"]:.0f} |')

cells.append(md(r"""
## Appendix

### A1. Estimator formulas

Notation: $\Delta X_n = X_{n+1} - X_n$, two-step increment $\Delta^{(2)} X_n = X_{n+2} - X_n$, $\theta_n = \theta(X_n)$, $\Phi_n$ = diffusion dictionary at $X_n$. All are solved as $Z^\top(\text{target}) = Z^\top(\text{regressor})\,c$ with instrument $Z = \theta_n$ (strong) or $Z = K(X_n)$ (weak). The **instrument** is the set of weights that each data point gets in the normal equations.

| estimator | drift target / regressor | diffusion target ($\Sigma_{il}$) / regressor |
|---|---|---|
| FD1 | $\Delta X_n/\Delta t$ / $\theta_n$ | $\Delta X_{n,i}\Delta X_{n,l}/(2\Delta t)$ / $\Phi_n$ |
| FD2 | $\big(4\Delta X_n - \Delta^{(2)}X_n\big)/(2\Delta t)$ / $\theta_n$ | $(4q^{(1)} - q^{(2)})/(4\Delta t)$, $q^{(m)}$ = products of $m$-step increments / $\Phi_n$ |
| DS | — | $r_i r_l/(2\Delta t)$, $r = \Delta X_n - \Delta t\,\hat b(X_n)$ / $\Phi_n$ |
| Trap | $\Delta X_n/\Delta t$ / $\tfrac12(\theta_n + \theta_{n+1})$ | $s_i s_l/\Delta t$, $s = \Delta X_n - \tfrac{\Delta t}{2}(\hat b(X_n) + \hat b(X_{n+1}))$ / $\Phi_n + \Phi_{n+1}$ |

For Trap the regressor depends on $X_{n+1}$, so it is an instrumental-variable problem. The fit minimises the two-stage least-squares objective $(B - Ac)^\top G^{-1}(B - Ac)$ with $G = Z^\top Z$.

### A2. Selection rules

- Path: $\hat c_k$ = best subset of size $k$ (MIOSR), $k = 0..12$, extended if a rule picks 12. Each drift component and each $\Sigma_{ij}$ is selected separately.
- **PASTIS:** $\hat k = \arg\max_k\, \big[I_k - k\log(n_0/p)\big]$, $I_k = -Q_k/(2s^2)$, $Q_k$ = the objective of the best $k$-term model, $s^2$ = full-library residual variance, $p = 0.001$, $n_0$ = size of the whole library of the target.
- **Robust PASTIS:** $W_k = \min (B - Ac)^\top H^{-1}(B - Ac)$ over the best $k$-term support, with $H = \sum_n \widehat{\mathrm{Var}}(y_n\mid X_n)\, z_n z_n^\top$ from a pilot fit (FD2, low-degree half of the dictionary). $\hat k = \arg\max\, [-W_k/2 - k\log(n_0/p)]$. If $H = s^2 G$ it equals PASTIS.
- **Weak PASTIS_h:** the same with row covariance $C_h = \sum_n K(X_n)K(X_n)^\top$ (equal noise per data point).
- **Weak PASTIS_w:** row covariance $\sum_n K K^\top \widehat{\mathrm{Var}}(y_n\mid X_n)$ from a weak pilot fit.
- **CV:** 5 contiguous time blocks, one-standard-error rule.
- In all cases the weights change only $\hat k$, not the coefficients.

### A3. Run settings

- 1000 trajectories per system, initial condition $N(0, I)$; 100 resamples of one trajectory each, the same for all methods.
- Gurobi: optimality gap 0, 60 s limit per solve, no ridge term.
- Weak-form grids: Gaussian bumps between the 1st and 99th percentile, width = spacing; bumps with almost no data removed. $K$ = <<K.double_well>> / <<K.vdp>> / <<K.lorenz>>.
- The Lorenz weak-form run is reduced: <<n_res_lorenz_weak>> resamples and 6 values of $\Delta t$.
- Section 6 uses trajectories 450–459 and true-support least squares (code below). Errors there are **per column**, not over the whole diffusion.

### A4. Timing

CPU seconds per resample (all estimators and $\Delta t$), same kind of path for both forms:

| system | path | strong: build sums | strong: fit | weak: build equations | weak: fit |
|---|---|---|---|---|---|
""" + '\n'.join(appx_t) + r"""

"Stopped early" means the path stops as soon as a larger $k$ can no longer win under the PASTIS rules. The weak form costs more: building the bump equations and their covariance, and longer paths. The Lorenz weak run timing is not reliable (the machine slept during the run).
"""))

cells.append(md("### A5. Two short code snippets\n\nHow the averaged % exact is computed from the saved tables (output stored, no need to re-run):"))
cells.append(code(CODE1, OUT1))
cells.append(md("The true-support least squares used in Section 6:"))
cells.append(code(CODE2))

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
left = [m for c in cells if c['cell_type'] == 'markdown' for m in re.findall(r'<<[^>]*>>', ''.join(c['source']))]
assert not left, left
out = os.path.join(ROOT, '06_project_summary_full.ipynb')
json.dump(nb, open(out, 'w'), indent=1, ensure_ascii=False)
print('wrote', out, os.path.getsize(out), 'bytes;', len(cells), 'cells')
