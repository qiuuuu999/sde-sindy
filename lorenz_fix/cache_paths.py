"""Stage 0: simulate Lorenz trajectories 450-459 once (same seeds as the main run) and
cache the sampled paths at levels 5, 10, 14 (dt = 0.001, 0.006, 0.02).
  .venv-miosr/bin/python lorenz_fix/cache_paths.py  ->  results/lorenz_fix/cache/traj<id>.npz"""
import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'src'), ROOT]
import numpy as np
from multiprocessing import Pool

LEVELS = [5, 10, 14]
TRAJS = list(range(450, 460))
OUT = os.path.join(ROOT, 'results', 'lorenz_fix', 'cache')


def one(t):
    import weakform as wf
    from systems import SYSTEMS
    from pipeline_sums import _restrict_cfg
    cfg = _restrict_cfg(SYSTEMS['lorenz'])
    f = os.path.join(OUT, f'traj{t}.npz')
    if os.path.exists(f):
        return t, 0.0
    t0 = time.time()
    S = wf.simulate_levels(cfg, t, levels=LEVELS)
    np.savez(f + '.tmp.npz', **{f'L{l}': s for l, s in zip(LEVELS, S)},
             dts=np.array([cfg.dts[l] for l in LEVELS]))
    os.replace(f + '.tmp.npz', f)
    return t, time.time() - t0


if __name__ == '__main__':
    with Pool(10) as p:
        for t, s in p.imap_unordered(one, TRAJS):
            print(f'traj {t} done in {s:.0f} s', flush=True)
