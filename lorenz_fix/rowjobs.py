"""Compute and save WTr rows (true drift fed) for (family, trajectory, dt) jobs, 10 workers.
  rows -> results/lorenz_fix/rows/<family>/t<id>_dt<dt>.npz
Families are built from a registry; box grids are built once (in the parent) and saved."""
import os, sys, time, json
for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from lfx import *
from multiprocessing import Pool

RROOT = os.path.join(ROOT, 'results', 'lorenz_fix', 'rows')
GDIR = os.path.join(ROOT, 'results', 'lorenz_fix', 'grids')


def grid(n):
    f = os.path.join(GDIR, f'box{n}.json')
    if n == 6:
        return box_grid(6)
    if not os.path.exists(f):
        os.makedirs(GDIR, exist_ok=True)
        g = box_grid(n)
        json.dump(g.to_dict(), open(f, 'w'))
    return wf.Grid.from_dict(json.load(open(f)))


def kmeans(K, order):
    f = os.path.join(GDIR, f'kmeans{K}.npz')
    if not os.path.exists(f):
        os.makedirs(GDIR, exist_ok=True)
        pb = kmeans_bumps(K)
        np.savez(f, c=pb.c, w=pb.w)
    z = np.load(f)
    return PointBumps(z['c'], z['w'], order)


def family(key):
    """key -> (test-function object or None for strong, weights, chunk)."""
    if key == 'strong':
        return grid(6), 'dict', None
    kind, *a = key.split('_')
    if kind == 'box':                       # box_<n>
        return grid(int(a[0])), 'kernel', None
    if kind == 'poly':                      # poly_<n>_<order>
        return wf.PolyGrid(grid(int(a[0])), int(a[1])), 'kernel', None
    if kind == 'four':                      # four_<n>_<freqs e.g. 1 or 12>
        return Modulated(grid(int(a[0])), fourier([int(c) for c in a[1]]), key), 'kernel', 8192
    if kind == 'dict':                      # dict_<n>
        return Modulated(grid(int(a[0])), dict_mods, key), 'kernel', 2048
    if kind == 'km':                        # km_<K>_<order>
        return kmeans(int(a[0]), int(a[1])), 'kernel', None
    raise KeyError(key)


def job(args):
    key, t, dt, with_ch = args
    out = os.path.join(RROOT, key, f't{t}_dt{dt}.npz')
    if os.path.exists(out):
        return key, t, dt, 0.0
    t0 = time.time()
    fam, w, ch = family(key)
    S = load(t, dt)
    R = rows(S, dt, fam, weights=w, chunk=ch)
    if with_ch and w == 'kernel':
        L = wf.LevelData(S, dt, CFG, fam)
        G = 0
        old = wf.CHUNK
        wf.CHUNK = ch or old
        try:
            for X0, _, _ in L.cov_chunks():
                G = G + wf._gram(fam.eval(X0), None)
        finally:
            wf.CHUNK = old
        R['Ch'] = G * (L.N / len(L.cov_idx))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out + '.tmp.npz', **R)
    os.replace(out + '.tmp.npz', out)
    return key, t, dt, time.time() - t0


def load_rows(key, t, dt):
    return dict(np.load(os.path.join(RROOT, key, f't{t}_dt{dt}.npz')))


def run(keys, dts=(0.001, 0.006, 0.02), trajs=TRAJS, with_ch=(), workers=10):
    for k in keys:                          # build shared grids once, in the parent
        family(k)
    jobs = [(k, t, dt, k in with_ch) for k in keys for dt in dts for t in trajs]
    jobs.sort(key=lambda j: -{0.001: 6, 0.006: 1, 0.02: 0.3}[j[2]])   # big ones first
    with Pool(workers) as p:
        for k, t, dt, s in p.imap_unordered(job, jobs):
            print(f'{time.strftime("%H:%M:%S")} {k} t{t} dt{dt}: {s:.0f} s', flush=True)


if __name__ == '__main__':
    keys = sys.argv[1].split(',')
    with_ch = sys.argv[2].split(',') if len(sys.argv) > 2 and sys.argv[2] else ()
    run(keys, with_ch=with_ch)
