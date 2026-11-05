"""Bump x Legendre polynomial (PolyGrid, 6^3) on the 10 cached
trajectories, true-support LS, WTr with the true drift fed -- exactly as diagnosis.md / stage1.
Rows: results/lorenz_fix/rows/poly_6_{1,2}/ (from rowjobs.run(['poly_6_1','poly_6_2'], dts=(0.001, 0.006))).
Writes results/lorenz_fix/poly_check.md and poly_check.csv (medians over the 10 trajectories)."""
from rowjobs import *
import csv

FAMS = [('strong', 'strong (dictionary as instrument)'), ('box_6', 'bumps 6^3, order 0'),
        ('poly_6_1', 'bumps 6^3 x Legendre, order 1'), ('poly_6_2', 'bumps 6^3 x Legendre, order 2'),
        ('box_12', 'bumps 12^3, order 0')]
DTS = (0.001, 0.006)
IDX = [DN.index(c) for c in SHOW]
out, rows = [], []

# reproduction check: trajectory 459 must match results/weakform/lorenz_shapecheck.md
chk = {}
for k in ('box_6', 'poly_6_1', 'poly_6_2'):
    R = load_rows(k, 459, 0.001)
    chk[k] = tsls(R['Aq'], R['Bq'], TQ)[1][IDX]

for dt in DTS:
    for k, lab in FAMS:
        E, D, C, K = [], [], [], None
        for t in TRAJS:
            R = load_rows(k, t, dt)
            K = len(R['Bq'])
            E.append(tsls(R['Aq'], R['Bq'], TQ)[1][IDX])
            D.append(np.nanmax(tsls(R['Ad'], R['Bd'], TD)[1]))
            s = np.flatnonzero(TQ[:, DN.index('Σ11')])
            C.append(cond(R['Aq'][:, s]))
        m = np.median(E, 0)
        rows.append(dict(dt=dt, family=k, label=lab, K=K, **{f'err_{c}': v for c, v in zip(SHOW, m)},
                         max_drift_err=float(np.median(D)), cond_S11=float(np.median(C)), n_traj=len(TRAJS)))

with open(os.path.join(ROOT, 'results', 'lorenz_fix', 'poly_check.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

L = ['# Bump x polynomial on the 10 cached Lorenz trajectories', '',
     'Setup exactly as `diagnosis.md`: trajectories 450-459 from `cache/`, WTr diffusion with the true drift fed, '
     'true-support least squares, relative error per column. Every number is the **median over the 10 trajectories**. '
     'cond = condition number of the column-normalised A on the true support of Σ11 (median). '
     'max drift err = max over b1-b3 of the WTr drift error (median).', '',
     'Reproduction check, trajectory 459, dt = 0.001 (must equal `results/weakform/lorenz_shapecheck.md`): ' +
     '; '.join(f'{k}: ' + ' / '.join(f'{v:.3f}' for v in chk[k]) for k in chk), '']
for dt in DTS:
    L += [f'## dt = {dt}', '', '| test functions | rows K | ' + ' | '.join(SHOW) + ' | max drift err | cond (Σ11 support) |',
          '|---|---|' + '---|' * len(SHOW) + '---|---|']
    for r in rows:
        if r['dt'] == dt:
            L.append(f"| {r['label']} | {r['K']} | " + ' | '.join(f"{100 * r['err_' + c]:.1f}%" for c in SHOW) +
                     f" | {100 * r['max_drift_err']:.2f}% | {r['cond_S11']:.0f} |")
    L.append('')
open(os.path.join(ROOT, 'results', 'lorenz_fix', 'poly_check.md'), 'w').write('\n'.join(L))
print('\n'.join(L))
