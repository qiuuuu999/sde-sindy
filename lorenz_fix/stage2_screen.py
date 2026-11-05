"""Stage 2 screen: true-support LS on the cached rows, 10 traj, dt 0.001 / 0.006 / 0.02.
Weightings: plain row LS; ÷ base-bump mass (C3); GLS with C_h = sum_n Z Z^T (C5, = 2SLS).
  -> results/lorenz_fix/screen_numbers.csv (+ printed)"""
import csv
from rowjobs import *

FAMS = [('strong', 'strong form (instrument = dictionary)'),
        ('box_6', 'plain bumps 6³ (current)'), ('box_12', 'plain bumps 12³'), ('box_4', 'plain bumps 4³'),
        ('poly_6_1', 'bump × {1,u} 6³ (order 1)'),
        ('four_6_1', 'C1 bump × {1, sin x_i, cos x_i} 6³'), ('four_6_12', 'C1 bump × freq 1,2 6³'),
        ('four_4_1', 'C1 bump × {1, sin x_i, cos x_i} 4³'), ('four_4_12', 'C1 bump × freq 1,2 4³'),
        ('dict_6', 'C2 bump × dictionary 6³'), ('dict_4', 'C2 bump × dictionary 4³'),
        ('km_198_0', 'C4 k-means bumps K=198'), ('km_198_1', 'C4 k-means K=198 × {1,u}'),
        ('km_945_0', 'C4 k-means bumps K=945'), ('km_945_1', 'C4 k-means K=945 × {1,u}')]
DTS = (0.001, 0.006, 0.02)
IDX = [DN.index(c) for c in SHOW]


def base_block(key, Kb):
    """index of the unmodulated block (rows K_j * 1)."""
    return CONST if key.startswith('dict') else 0


def weights(key, R, how):
    if how == 'plain':
        return None
    m = R['mass']
    Kb = {'box': None}.get(key.split('_')[0])
    K = len(m)
    if key.startswith(('four', 'dict', 'poly', 'km')) and not key.endswith('_0'):
        fam = family(key)[0]
        Kb = fam.Kb if hasattr(fam, 'Kb') else len(fam.keep)
        b = base_block(key, Kb)
        bm = m[b * Kb:(b + 1) * Kb]
        return 1.0 / bm[np.arange(K) % Kb]
    return 1.0 / m


def one(key, R, how):
    A, B, Ad, Bd = R['Aq'], R['Bq'], R['Ad'], R['Bd']
    w = None
    if how == 'GLS':
        if 'Ch' not in R:
            return None
        C = R['Ch']
        for eps in (1e-12, 1e-10, 1e-8, 1e-6):
            try:
                Lc = np.linalg.cholesky(C + eps * np.diag(np.diag(C))); break
            except np.linalg.LinAlgError:
                continue
        A, B, Ad, Bd = (np.linalg.solve(Lc, M) for M in (A, B, Ad, Bd))
    elif how == 'mass':
        w = weights(key, R, how)
    e = tsls(A, B, TQ, w)[1]
    ed = np.nanmax(tsls(Ad, Bd, TD, w)[1])
    return np.r_[e[IDX], ed, cond(A, w)]


if __name__ == '__main__':
    rows_out = []
    for dt in DTS:
        for key, lab in FAMS:
            if not os.path.exists(os.path.join(RROOT, key, f't459_dt{dt}.npz')):
                continue
            Rs = [load_rows(key, t, dt) for t in TRAJS]
            for how in ('plain', 'mass', 'GLS'):
                if key == 'strong' and how != 'plain':
                    continue
                v = [one(key, R, how) for R in Rs]
                if v[0] is None:
                    continue
                med = np.median(np.array(v), 0)
                rows_out.append(dict(dt=dt, key=key, label=lab, weighting=how, K=len(Rs[0]['Bq']),
                                     **{c: med[i] for i, c in enumerate(SHOW)}, drift=med[4], cond=med[5]))
                r = rows_out[-1]
                print(f"dt={dt} {key:10s} {how:5s} K={r['K']:5d} " + ' / '.join(f'{100*r[c]:6.2f}' for c in SHOW)
                      + f"  drift {100*r['drift']:.2f}  cond {r['cond']:.1e}", flush=True)
    with open(os.path.join(ROOT, 'results', 'lorenz_fix', 'screen_numbers.csv'), 'w') as f:
        w = csv.DictWriter(f, list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
