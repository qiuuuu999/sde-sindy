"""Stage 1 diagnosis numbers -> results/lorenz_fix/stage1_numbers.txt"""
from rowjobs import *
import io
out = io.StringIO()
def P(*a):
    print(*a); print(*a, file=out)
FAMS = ['strong', 'box_6', 'box_12']
DTS = (0.001, 0.006, 0.02)
IDX = {c: DN.index(c) for c in SHOW}
FAIL = ['Σ11', 'Σ22', 'Σ33']
def fmt(e): return ' / '.join(f'{100*e[IDX[c]]:.1f}' for c in SHOW)
P('K rows: ' + ', '.join(f'{k}={len(load_rows(k,450,0.001)["Bq"])}' for k in FAMS))

P('\n== Q1 noise-free targets (median over 10 traj; rel err % for ' + '/'.join(SHOW) + ')')
for dt in DTS:
    for k in FAMS:
        res = {'actual': [], 'left-point 2Σ(X_n)': [], 'A c_true (exact)': [], 'noise part only': [], 'bias part only': []}
        for t in TRAJS:
            R = load_rows(k, t, dt); A = R['Aq']; c = TQ
            Ac = A @ c
            res['actual'].append(tsls(A, R['Bq'], c)[1])
            res['left-point 2Σ(X_n)'].append(tsls(A, R['Bq_left'], c)[1])
            res['A c_true (exact)'].append(tsls(A, Ac, c)[1])
            # error of B = A c + (Bq - Bq_left) [noise + O(dt)] and B = A c + (Bq_left - A c) [regressor mismatch]
            res['noise part only'].append(tsls(A, Ac + R['Bq'] - R['Bq_left'], c)[1])
            res['bias part only'].append(tsls(A, R['Bq_left'], c)[1])
        for n, v in res.items():
            if n == 'bias part only': continue
            P(f'dt={dt} {k:7s} {n:22s} {fmt(np.median(v, 0))}')

P('\n== Q2 bias vs variance over 10 trajectories (true-support LS per trajectory)')
P('   per column: |mean est - c|/|c| (bias), RMS over traj of |est - mean|/|c| (spread), median per-traj err, pooled-rows err')
for dt in DTS:
    for k in FAMS:
        Rs = [load_rows(k, t, dt) for t in TRAJS]
        ests = np.array([tsls(R['Aq'], R['Bq'], TQ)[0] for R in Rs])          # (10, p, P)
        errs = np.array([tsls(R['Aq'], R['Bq'], TQ)[1] for R in Rs])
        m = ests.mean(0)
        pool = tsls(sum(R['Aq'] for R in Rs), sum(R['Bq'] for R in Rs), TQ)[1]
        line = []
        for cn in FAIL:
            c = IDX[cn]; nrm = np.linalg.norm(TQ[:, c])
            bias = np.linalg.norm(m[:, c] - TQ[:, c]) / nrm
            spread = np.sqrt(np.mean(np.sum((ests[:, :, c] - m[:, c]) ** 2, 1))) / nrm
            line.append(f'{cn} bias {100*bias:5.1f} spread {100*spread:5.1f} med {100*np.median(errs[:, c]):5.1f} pooled {100*pool[c]:5.1f}')
        P(f'dt={dt} {k:7s} ' + ' | '.join(line))

P('\n== Q2b per-coefficient, dt=0.001, box_6, Σ11 and Σ33 (true, mean est, std)')
Rs = [load_rows('box_6', t, 0.001) for t in TRAJS]
ests = np.array([tsls(R['Aq'], R['Bq'], TQ)[0] for R in Rs])
for cn in ('Σ11', 'Σ22', 'Σ33'):
    c = IDX[cn]
    for i in np.flatnonzero(TQ[:, c]):
        P(f'  {cn} {term_name(CFG.diff_E[i]):8s} true {TQ[i,c]:+.3f}  mean {ests[:,i,c].mean():+.3f}  std {ests[:,i,c].std():.3f}')

P('\n== Q3 collinearity on the true support of each failing column (traj 450 and median over 10), dt=0.001')
for cn in FAIL:
    c = IDX[cn]; s = np.flatnonzero(TQ[:, c]); names = [term_name(CFG.diff_E[i]) for i in s]
    for k in FAMS:
        smin, vecs, conds = [], [], []
        for t in TRAJS:
            A = load_rows(k, t, 0.001)['Aq'][:, s]; An = A / np.linalg.norm(A, axis=0)
            U, sv, Vt = np.linalg.svd(An, full_matrices=False)
            v = Vt[-1] * np.sign(Vt[-1][np.argmax(abs(Vt[-1]))])
            smin.append(sv[-1]); vecs.append(v); conds.append(sv[0] / sv[-1])
        A = load_rows(k, 450, 0.001)['Aq'][:, s]
        cosm = (A / np.linalg.norm(A, axis=0)).T @ (A / np.linalg.norm(A, axis=0))
        corr = np.corrcoef(A.T)
        i0 = names.index('1')
        P(f'{cn} {k:7s} terms {names}  smin med {np.median(smin):.2e}  cond med {np.median(conds):.1e}')
        P(f'      smallest-sv vector (traj 450): ' + ', '.join(f'{n} {x:+.2f}' for n, x in zip(names, vecs[0])))
        P(f'      cos(col "1", col X):  ' + ', '.join(f'{n} {cosm[i0, j]:.5f}' for j, n in enumerate(names) if j != i0)
          + ' | Pearson corr: ' + ', '.join(f'{n} {corr[i0, j]:.4f}' for j, n in enumerate(names) if j != i0))

P('\n== Q4 which rows carry the residual r = Bq - Aq c_true (column Σ11, dt=0.001)')
for k in ('box_6', 'box_12'):
    g = grid(int(k.split('_')[1])); n = len(g.centers[0])
    edge = np.any((g.keep == 0) | (g.keep == n - 1), 1)
    sh5, sh10, edge_sh, massrank, e_all, e_drop = [], [], [], [], [], []
    for t in TRAJS:
        R = load_rows(k, t, 0.001); A, B = R['Aq'], R['Bq'][:, 0]
        r = B - A @ TQ[:, 0]; r2 = r ** 2; o = np.argsort(-r2)
        K = len(r)
        sh5.append(r2[o[:max(1, K // 20)]].sum() / r2.sum()); sh10.append(r2[o[:K // 10]].sum() / r2.sum())
        edge_sh.append(r2[edge].sum() / r2.sum())
        # mass of the top-10% residual rows relative to the median mass
        massrank.append(np.median(R['mass'][o[:K // 10]]) / np.median(R['mass']))
        # residual-share vs mass-share correlation
        keep = np.ones(K, bool); keep[o[:K // 10]] = False
        e_all.append(tsls(A, R['Bq'], TQ)[1][0]); e_drop.append(tsls(A[keep], R['Bq'][keep], TQ)[1][0])
    R = load_rows(k, 450, 0.001); r2 = (R['Bq'][:, 0] - R['Aq'] @ TQ[:, 0]) ** 2
    cm = np.corrcoef(np.log(R['mass']), np.log(r2 + 1e-300))[0, 1]
    P(f'{k}: K={len(edge)}, edge rows {edge.mean()*100:.0f}% of rows carry {100*np.median(edge_sh):.0f}% of ||r||^2; '
      f'top 5% rows carry {100*np.median(sh5):.0f}%, top 10% carry {100*np.median(sh10):.0f}%; '
      f'median mass of top-10% rows = {np.median(massrank):.1f}x median mass; corr(log mass, log r^2) = {cm:.2f}; '
      f'Σ11 err {100*np.median(e_all):.1f}% -> {100*np.median(e_drop):.1f}% when the top-10% residual rows are dropped')
    # residual per unit mass: is r^2 ~ mass (pure noise, constant per point) ?
    rpm = r2 / R['mass']
    P(f'      r^2/mass spread (traj 450): 10/50/90% = ' + ' / '.join(f'{x:.2e}' for x in np.quantile(rpm, [.1, .5, .9])))

P('\n== Q5 row scaling (median rel err %, ' + '/'.join(SHOW) + '; cond)')
for dt in DTS:
    for k in ('box_6', 'box_12'):
        for wn in ('none', '1/mass', '1/sqrt(mass)', 'GLS C_h'):
            errs, conds = [], []
            for t in TRAJS:
                R = load_rows(k, t, dt); A, B = R['Aq'], R['Bq']
                if wn == 'GLS C_h':
                    Lc = np.linalg.cholesky(R['Ch'] + 1e-10 * np.diag(np.diag(R['Ch'])))
                    A, B = np.linalg.solve(Lc, A), np.linalg.solve(Lc, B); w = None
                else:
                    w = {'none': None, '1/mass': 1 / R['mass'], '1/sqrt(mass)': 1 / np.sqrt(R['mass'])}[wn]
                errs.append(tsls(A, B, TQ, w)[1]); conds.append(cond(A, w))
            P(f'dt={dt} {k:7s} {wn:13s} {fmt(np.median(errs, 0))}   cond {np.median(conds):.1e}')
open(os.path.join(ROOT, 'results', 'lorenz_fix', 'stage1_numbers.txt'), 'w').write(out.getvalue())
