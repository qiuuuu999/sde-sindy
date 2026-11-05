"""Build 06_project_summary.ipynb: the short project summary. Main text only (Sections 0-6, about 3,500 words): no appendix, no code cells.
The long version with every detail is built by make_notebook_06_full.py -> 06_project_summary_full.ipynb.

Every number in the notebook is read or computed here from a results file. Nothing is re-run.
    .venv-miosr/bin/python make_notebook_06.py
"""
import base64, json, os, re, sys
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
_q = errs['double_well']
N['dw_drift_dt0'] = f"{_q[(_q.target == 'drift') & (_q.variant == 'main')].dt.min():g}"   # dt used by errm (finest)
vt = SYSTEMS['vdp']
Qv = true_diffusion('vdp', vt.diff_E, vt.pairs)
small = sorted({abs(v) for v in Qv[Qv != 0]})[:2]
N['vdp_small'] = ' and '.join(f'{v:g}' for v in small)
N['vdp_lam'] = f'{vt.lam_diff:g}'

# figure: reproduction (Err_m vs dt), new and simple
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), dpi=150)
cols = {'FD1': '#d62728', 'DS': '#9467bd', 'FD2': '#ff7f0e', 'Trap': '#2ca02c'}
for ax, (s, tgt, var, meths, title) in zip(axes, [
        ('double_well', 'drift', 'main', ('FD1', 'FD2', 'Trap'), 'Double-well drift'),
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
for ax in axes:
    ax.legend(frameon=False, fontsize=8)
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


# ---------------------------------------------------------------------------
# extra numbers for the short main text
# ---------------------------------------------------------------------------
def maxdeg(E):
    return int(np.asarray(E).sum(1).max())


sys_rows = []
for s, diff_txt in (('double_well', r'$\Sigma = \tfrac12(1 + x^2/4)^2$'),
                    ('vdp', r'$\Sigma = \tfrac18\,\mathrm{diag}\big((1 + 0.3x_2)^2,\ (0.5 + 0.2x_1)^2\big)$'),
                    ('lorenz', r'$\Sigma = \tfrac12\sigma\sigma^\top$, $\sigma$ with entries $1 \pm \sin x_j$ and $\sin x_1$')):
    c = SYSTEMS[s]
    E = c.drift_E[c.drift_variants[c.primary]]
    dd = maxdeg(E)
    if c.diff_sin:
        dic = (f'drift: monomials up to degree {dd} ({len(E)} terms); diffusion: monomials in '
               f'$\\sin x_i$ up to degree {maxdeg(c.diff_E)} ({len(c.diff_E)} terms)')
    else:
        dic = f'monomials up to degree {dd} ({len(E)} terms)'
    sys_rows.append(f'| {NICE[s]} | {c.d} | {diff_txt} | {dic} |')
N['deg_dw'] = maxdeg(SYSTEMS['double_well'].drift_E[SYSTEMS['double_well'].drift_variants[SYSTEMS['double_well'].primary]])

trap_rows = []
for s in SYS:
    for tgt in ('drift', 'diff'):
        vals = []
        for rule in ('CV', 'PASTIS', 'PASTIS_rob'):
            if rule not in set(past[s].solver):
                vals.append('—')
            else:
                vals.append(pct(avg_exact(past[s], 'exact', dict(solver=rule, target=tgt, method='Trap'))))
        trap_rows.append(f'| {NICE[s]} | {"drift" if tgt == "drift" else "diffusion"} | ' + ' | '.join(vals) + ' |')

SH4 = ['Σ11', 'Σ22', 'Σ31', 'Σ33']
lor_short = []
for fam, lab in (('strong', 'strong form (reference)'), ('box_6', 'bumps 6³ (as in the main run)'),
                 ('poly_6_1', 'bumps 6³ × Legendre, order 1'), ('poly_6_2', 'bumps 6³ × Legendre, order 2')):
    r = P[(fam, 0.001)]
    lor_short.append(f'| {lab} | {int(r.K)} | ' + ' | '.join(pe(getattr(r, f'err_{c}')) for c in SH4) + ' |')
N['sig31_box6'] = pe(P[('box_6', 0.001)].err_Σ31)
N['lor_wrange'] = f'{wl.min():.0f}–{wl.max():.0f}'

for s in SYS:
    d = SYSTEMS[s].dts
    N[f'dtr_{s}'] = f'{d.min():g} to {d.max():g}'
N['n_traj'] = 1000
N['ndt_lorenz_weak'] = int(weak['lorenz'].dt.nunique())

# ---------------------------------------------------------------------------
# notebook text (main text only: no appendix, no code cells)
# ---------------------------------------------------------------------------
cells = []
cells.append(md(r"""
# Learning drift and diffusion of SDEs by sparse regression: summary so far

All numbers come from saved result files.

## 0. Summary

- **Goal.** Learn the drift and the diffusion of an SDE from one sampled trajectory, by sparse regression over a dictionary of candidate terms.
- **Reproduction.** We reproduced Wanner & Mezić (arXiv 2306.17814) at full scale. Their main claim holds: first-order estimators have error proportional to $\Delta t$, and second-order ones do better.
- **Solver and selection.** Exact best-subset selection (MIOSR) replaced thresholding (STLSQ) and removed most odd results. The number of terms is chosen by PASTIS, an information criterion. With each data point weighted by its own noise level ("robust PASTIS"), it is as good as or better than cross-validation, and <<t_ratio_double_well>>–<<t_ratio_vdp>>× faster.
- **Weak form.** Following Eshwar & Honnavar (arXiv 2603.20904), the regression is weighted by Gaussian bumps in state space. This handles the uneven noise of the double well without any noise estimate (Trap / WTr, no weighting: <<ab_trap_strong_plain>>% → <<ab_trap_weak_h>>% exact). Elsewhere it matches the strong form.
- **Lorenz.** Weak-form Lorenz diffusion fails. Wide bumps cannot tell $\sin^2$ from a constant. Even when only the true terms are fitted, the error is <<box6_001>> (Σ11 / Σ22 / Σ33), against <<strong001>> for the strong form.

**The pipeline.** Every method in this summary goes through the same steps:

| step | data | target | regression | solver | choice of $k$ | output |
|---|---|---|---|---|---|---|
| options | one trajectory, step $\Delta t$ | estimator: FD1 / FD2 / DS / Trap | strong form or weak form | best subset of $k$ terms (MIOSR) | CV / PASTIS / robust PASTIS | sparse model |

- Section 2 is about the **target**: the four estimators of Wanner & Mezić, which we reproduced.
- Section 3 is about the **solver**: thresholding replaced by exact best-subset selection.
- Section 4 is about the **choice of $k$**: cross-validation replaced by an information criterion, then by its weighted version.
- Section 5 is about the **regression**: the strong form against the weak form.
- Section 6 is about the one case where the weak form fails, Lorenz diffusion.
"""))

cells.append(md(r"""
## 1. The problem

An **SDE** (stochastic differential equation) describes a state $X_t$ that moves by a deterministic part plus random noise:

$$dX = b(X)\,dt + \sigma(X)\,dW .$$

- $b$ is the **drift**: the average direction of motion.
- $\sigma$ sets the size of the noise. $W$ is Brownian motion.
- We learn the **diffusion** $\Sigma = \tfrac12 \sigma\sigma^\top$, because it is what the data measure directly. It is a symmetric matrix, so we fit each pair $\Sigma_{ij}$ with $i \ge j$.

**Data.** One long trajectory, sampled every $\Delta t$. The drift and the diffusion are never observed directly; they must be estimated from the increments between samples. These estimates are biased, and the bias grows with $\Delta t$. That is why the choice of estimator matters. Finding better estimators is the subject of Wanner & Mezić.

**Method.** Each component of $b$ and each $\Sigma_{ij}$ is written as a sum of candidate terms from a **dictionary** $\theta(x)$ (for example $1, x, x^2, \dots$). We look for a **sparse** coefficient vector $c$, with only a few non-zero entries, so that $b_i(x) \approx \theta(x)^\top c$.

**Test systems** (the three from Wanner & Mezić, Sec. 7). Drifts: double well $0.5x - x^3$; Van der Pol $\dot x_1 = x_2$, $\dot x_2 = (1 - x_1^2)x_2 - x_1$; Lorenz with parameters 10, 28, 8/3.

| system | dimension | true diffusion | dictionary |
|---|---|---|---|
""" + '\n'.join(sys_rows) + r"""

For Lorenz, $\sigma = \begin{pmatrix} 1+\sin x_2 & 0 & \sin x_1 \\ 0 & 1+\sin x_3 & 0 \\ \sin x_1 & 0 & 1-\sin x_2 \end{pmatrix}$.

True non-zero diffusion terms (zero pairs omitted):

| system | pair | true terms |
|---|---|---|
""" + '\n'.join(truth_rows) + r"""

**Run settings.** For each system, <<n_traj>> trajectories were simulated with the Euler–Maruyama scheme (the simplest time-stepping scheme for SDEs). For the reproduction, as in the paper, all <<n_traj>> are fitted and the average estimate is compared with the truth. To compare methods, each trajectory is fitted on its own, and every method is scored on the same <<n_res>> trajectories, so that the comparison is fair. $\Delta t$ runs from <<dtr_double_well>> for the double well and from <<dtr_vdp>> for Van der Pol and Lorenz.

**Two scores**, used throughout. A **resample** is one independent trajectory.
- **% exact**: the share of resamples where the selected terms are exactly the true terms (no extra term, none missing, over the whole drift or the whole diffusion).
- **Coefficient error**: $\lVert \hat c - c \rVert / \lVert c \rVert$ over all coefficients of the drift (or the diffusion), median over resamples.
"""))

cells.append(md(r"""
## 2. Starting point: reproducing Wanner & Mezić

*Problem: the paper's claims about estimator accuracy needed checking at full scale → we reran its Section 7 → the main claim holds, but the paper's solver is not reliable.*

The drift and the diffusion are not observed directly. The paper builds a regression **target** from the sampled increments $\Delta X_n = X_{n+1} - X_n$. There are four **estimators** (ways to build the target):

| name | drift target | diffusion target | order |
|---|---|---|---|
| **FD1** (first-order difference) | $\Delta X_n/\Delta t$ | $\Delta X_n \Delta X_n^\top / (2\Delta t)$ | 1 |
| **FD2** (second-order difference) | combines one-step and two-step increments to cancel the $O(\Delta t)$ term | the same idea for the squared increments | 2 |
| **DS** (drift-subtracted) | — | squared increment after removing $\Delta t\,\hat b(X_n)$ | 1, smaller constant |
| **Trap** (trapezoidal) | $\Delta X_n/\Delta t$, against the average $\tfrac12(\theta(X_n) + \theta(X_{n+1}))$ | squared increment after removing $\tfrac{\Delta t}{2}(\hat b(X_n) + \hat b(X_{n+1}))$ | 2 (drift) |

"Order $p$" means that the bias of the estimate shrinks like $\Delta t^p$.

We used the paper's settings and its STLSQ thresholds, with <<n_traj>> trajectories per system. The error in the figure is the paper's $\text{Err}_m$: the relative error of the **average** estimate over the <<n_traj>> trajectories, so it measures bias.

![reproduction_order.png](attachment:reproduction_order.png)

In the double-well drift, FD2 and Trap are not better than FD1 at small $\Delta t$ ($\text{Err}_m$ at $\Delta t = <<dw_drift_dt0>>$: FD1 <<dw_drift_fd1>>, FD2 <<dw_drift_fd2>>, Trap <<dw_drift_trap>>); Section 3 explains why.

**What holds.** First-order estimators have slope ≈ 1 everywhere. Second-order behaviour is visible over about one decade of $\Delta t$. In the Van der Pol drift panel, FD2 and Trap go flat below $\Delta t \approx 0.01$. This floor is set by the limited amount of data, not by $\Delta t$.

**The paper's solver.** In Van der Pol diffusion, the printed threshold is larger than two of the true coefficients, so these terms are always deleted. Small changes of the threshold change the results a lot. So the paper's solver is not reliable, and this is why it was replaced (Section 3).
""", att=['figures/summary/reproduction_order.png']))

cells.append(md(r"""
## 3. The solver: STLSQ → MIOSR

*Problem: thresholding kept spurious terms and deleted small true ones → we switched to exact best-subset selection → most odd results disappeared.*

- **STLSQ** (sequentially thresholded least squares, used in the paper). It fits by least squares, deletes coefficients below a threshold $\lambda$, refits, and repeats. The result depends strongly on $\lambda$. A true term smaller than $\lambda$ can never survive.
- **MIOSR** (mixed-integer optimized sparse regression, in PySINDy). For a given number of terms $k$, it finds the **best subset** of exactly $k$ terms. Gurobi solves it exactly.
- With MIOSR there is no threshold. What remains is to choose $k$ (Section 4).

Why the switch was needed. In the double-well drift panel of the Section 2 figure, FD2 and Trap are no better than FD1 at small $\Delta t$, against the theory. The cause was spurious high-degree terms kept by thresholding. Together with the Van der Pol threshold problem, this showed that the solver, not the estimator, was limiting the results.

Before and after, <<n_res>> resamples, the same data for both solvers. Here MIOSR chooses $k$ by cross-validation.

| | STLSQ | MIOSR |
|---|---|---|
| Double-well drift, FD2, % exact (avg over $\Delta t \le 0.01$) | <<dw_drift_FD2_STLSQ>> | <<dw_drift_FD2_MIOSR>> |
| Double-well drift, Trap, % exact (avg over $\Delta t \le 0.01$) | <<dw_drift_Trap_STLSQ>> | <<dw_drift_Trap_MIOSR>> |
| Double-well drift, Trap, % with an extra term, finest $\Delta t$ | <<dw_drift_trap_extra_STLSQ>> | <<dw_drift_trap_extra_MIOSR>> |
| Double-well drift, Trap, coefficient error, finest $\Delta t$ | <<dw_drift_trap_err_STLSQ>> | <<dw_drift_trap_err_MIOSR>> |
| Van der Pol diffusion, Trap, % with a missing term, finest $\Delta t$ | <<vdp_diff_trap_miss_STLSQ>> | <<vdp_diff_trap_miss_MIOSR>> |
| Van der Pol diffusion, Trap, coefficient error, finest $\Delta t$ | <<vdp_diff_trap_err_STLSQ>> | <<vdp_diff_trap_err_MIOSR>> |

With MIOSR the estimators separate in the order the paper predicts (Trap best, FD1 worst).
"""))

cells.append(md(r"""
## 4. Choosing the number of terms: CV → PASTIS → robust PASTIS

*Problem: cross-validation was slow and kept adding small extra terms → we tested other rules, chose PASTIS, and added noise weighting → robust PASTIS is the most reliable rule tested.*

Cross-validation (CV) was slow and kept adding small extra terms. Other ways to choose $k$ were considered: selection rules from the SPIDER dissertation and the PASTIS paper. These were tested, and PASTIS worked best.

MIOSR gives the best model for each $k = 0, 1, \dots, 12$ (the **path**). A rule then picks one $k$.

- **PASTIS** (Gerardos & Ronceray, PRL 2025). An information criterion: pick $k$ to maximise (log-likelihood gain) − $k \log(n_0/p)$. Here $n_0$ is the library size and $p = 0.001$ is the accepted chance of keeping a false term. It assumes the noise has the **same size at every data point**.
- **Robust PASTIS** (our addition). The same rule, with each data point weighted by its own noise level. It was added because plain PASTIS does poorly on uneven noise.

% exact with Trap, averaged over $\Delta t \le 0.01$, <<n_res>> resamples (no CV run exists for Lorenz):

| system | target | CV | PASTIS | robust PASTIS |
|---|---|---|---|---|
""" + '\n'.join(trap_rows) + r"""

**Why the double well needs the weighting.** The double-well noise is very uneven, so a few very noisy tail points can make a high power look useful. Plain PASTIS keeps those terms; robust PASTIS gives those points less weight and drops them.

**FD1 is never exact for diffusion, and that is correct.** The FD1 target has a bias of order $\Delta t$, and that bias contains real dictionary terms. The rules detect them. These extra terms are predictable.

**Cost.** PASTIS is <<t_ratio_double_well>>× faster than CV for the double well and <<t_ratio_vdp>>× faster for Van der Pol (CPU time per resample), which made the full Lorenz run possible.
"""))

cells.append(md(r"""
## 5. The weak form

*Problem: with the solver and the choice of $k$ working, the weak form could be tested → we weighted the regression by bumps in state space → it handles uneven noise and matches the strong form, except Lorenz diffusion.*

With the solver and the choice of $k$ working well, the weak form could finally be tried.

**What it is.** We follow Eshwar & Honnavar (arXiv 2603.20904). In the strong form, least squares solves

$$\sum_n \theta(X_n)\, y_n = \sum_n \theta(X_n)\,\theta(X_n)^\top c ,$$

where $y_n$ is the target of one of the four estimators. The weak form replaces the weights $\theta(X_n)$ by **Gaussian bumps** $K_j$ placed on a grid in state space:

$$\sum_n K_j(X_n)\, y_n = \sum_n K_j(X_n)\,\theta(X_n)^\top c, \qquad j = 1,\dots,K .$$

Each bump gives one equation: a local average of the data near the bump centre. The weak versions of the estimators are called WF1, WF2, WDS and WTr.

- Each bump is evaluated at the start of the step, $X_n$, so it does not depend on the noise in that step.
- $K$ = <<K.double_well>> bumps (double well), <<K.vdp>> (Van der Pol), <<K.lorenz>> (Lorenz). Bump width = grid spacing.
- Drift and diffusion are fitted separately, as in the paper.
- Term selection uses the same MIOSR path and PASTIS. "No weighting" (PASTIS_h) assumes equal noise at every data point, like plain PASTIS. "Weighted" (PASTIS_w) uses a pilot noise estimate, like robust PASTIS.
- Identity check: replacing the bumps by the dictionary $\theta$ reproduces the strong form to round-off.

**Double-well diffusion: strong vs weak, with and without weighting** (% exact, averaged over $\Delta t \le 0.01$):

![double_well_2x2.png](attachment:double_well_2x2.png)

- With no weighting, the weak form picks the right model most of the time (Trap / WTr: <<ab_trap_weak_h>>% weak, <<ab_trap_strong_plain>>% strong). So the data are usable; the strong form is very sensitive to uneven noise.
- It is not the order of the difference formula: FD1 fails as badly as FD2.

**All three systems, Trap vs WTr (both weighted).** % exact averaged over $\Delta t \le 0.01$; coefficient error at the finest $\Delta t$:

| system | target | strong % exact | weak % exact | finest $\Delta t$ | strong error | weak error |
|---|---|---|---|---|---|---|
""" + '\n'.join(tw_rows) + r"""

The Lorenz weak-form run is reduced: <<n_res_lorenz_weak>> resamples for both forms (so its percentages move in steps of 10) and <<ndt_lorenz_weak>> values of $\Delta t$.

With weighting, the weak form matches the strong form, except Lorenz diffusion.
""", att=['figures/summary/double_well_2x2.png']))

cells.append(md(r"""
## 6. Lorenz diffusion: the one failure

*Problem: weak-form Lorenz diffusion is never exact → we fitted only the true terms and tried bump × polynomial test functions → wide bumps cannot tell $\sin^2$ from a constant, and polynomials do not change this.*

In the full run, weak-form Lorenz diffusion is never exact (<<lor_weak_pipe_exact>>%), and the coefficient error at the finest $\Delta t$ is <<lor_weak_pipe_err>>. Lorenz drift is fine.

**Clean check.** To separate the test functions from the selection step, we fit **only the true terms** by least squares (WTr, true drift given), on 10 trajectories. Relative error per column at $\Delta t = 0.001$, medians over the 10 trajectories:

| test functions | equations $K$ | $\Sigma_{11}$ | $\Sigma_{22}$ | $\Sigma_{31}$ | $\Sigma_{33}$ |
|---|---|---|---|---|---|
""" + '\n'.join(lor_short) + r"""

The strong reference is fitted the same way (plain least squares, true terms only), so it is slightly worse than the strong form in the full run.

**What was tried.** Bump × Legendre polynomials. Each bump is also multiplied by $u_i$ (order 1) and by $P_2(u_i)$ (order 2), where $u_i$ is the distance from the bump centre in units of its width. This helps only a little.

**Diagnosis.**
- Multiplying a bump by $x$ helps terms that are positive on one side of the bump and negative on the other, such as $\sin x$, which a plain bump averages to zero. But the pure sine column, $\Sigma_{31} = \sin x_1$, is already fine with plain bumps (<<sig31_box6>> error).
- The failure is $\sin^2$ against the constant. The bumps are <<lor_wrange>> wide, and $\sin^2$ repeats every $\pi$. Inside a bump, $\sin^2$ averages to ½ and looks like a constant (cosine similarity between the two columns <<cos6>>, strong form <<cos_strong>>).
- Multiplying by polynomials does not change this.

**GLS.** Weighting the bump equations by their noise covariance (GLS) lowers the true-support error at $\Delta t = 0.001$ to <<gls6>> (Σ11 / Σ22 / Σ33); this is one quick check, not yet run through term selection.
"""))

# ---------------------------------------------------------------------------
# checks and output
# ---------------------------------------------------------------------------
nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
assert all(c['cell_type'] == 'markdown' for c in cells), 'no code cells'
mdtext = [''.join(c['source']) for c in cells]
left = [m for t in mdtext for m in re.findall(r'<<[^>]*>>', t)]
assert not left, left
alltext = '\n'.join(mdtext)
low = alltext.lower()
words = len(re.sub(r'!\[[^\]]*\]\([^)]*\)', ' ', alltext).split())
n_tab = len(re.findall(r'^\|[-|]+\|$', alltext, flags=re.M))
n_fig = alltext.count('](attachment:')
print(f'text: {words} words (incl. tables and LaTeX), {n_tab} tables, {n_fig} figures')
out = os.path.join(ROOT, '06_project_summary.ipynb')
json.dump(nb, open(out, 'w'), indent=1, ensure_ascii=False)
print('wrote', out, os.path.getsize(out), 'bytes;', len(cells), 'cells')
