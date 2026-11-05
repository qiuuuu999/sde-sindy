"""Streaming per-trajectory pipeline.

The SDE is integrated in chunks of CHUNK Euler-Maruyama steps.  Each chunk is a
transient buffer; for every sampling period dt = m*h the samples falling in the
chunk are folded into that level's normal-equation sums and discarded.  The full
path is never stored.

The drift-subtracted and trapezoidal diffusion estimators need the drift
estimate of the same trajectory (paper Sec. 7), which is only known after the
whole trajectory has been seen.  We therefore make two passes: pass 1 streams
all drift sums (and the FD1/FD2 diffusion sums), the drift is solved, then the
trajectory is regenerated bit-for-bit from the same seed and pass 2 streams the
drift-corrected diffusion sums.  Pass 2 checks that it reproduces the pass-1
final state exactly.
"""
import numpy as np

from systems import eval_dict, nb_seed, nb_normals
from estimators import (pass1_sums, pass2_sums, add_into, estimate_drift,
                        estimate_diffusion, DRIFT_METHODS, DIFF_METHODS)

CHUNK = 1 << 20


class Level:
    def __init__(self, m, h, cfg, checkpoints_steps=None, track_pass2_ck=False):
        self.m = int(m)
        self.dt = self.m * h
        self.cfg = cfg
        self.tail = None            # last (up to) 2 samples not yet closed as rows
        self.acc1 = {}
        self.acc2 = {}
        self.nrows = 0
        self.ck_steps = checkpoints_steps or []
        self.snap1 = []             # pass-1 snapshots at checkpoints
        self.track_pass2_ck = track_pass2_ck
        self.acc2_ck = []           # per-checkpoint pass-2 sums
        self.alpha_ck = []          # per-checkpoint primary drift (FD1, Trap)
        self.alpha = None

    def _samples(self, buf, g0, n):
        # buf[j] holds the state at global step g0 + 1 + j, j < n
        m = self.m
        first = ((g0 + 1 + m - 1) // m) * m
        j0 = first - (g0 + 1)
        if j0 >= n:
            return None
        return buf[j0:n:m]

    def _rows(self, new):
        S = new if self.tail is None else np.concatenate([self.tail, new], axis=0)
        self.tail = S[-2:].copy()
        if S.shape[0] < 3:
            return None
        return S

    def _dicts(self, S):
        cfg = self.cfg
        Th = eval_dict(S, cfg.drift_E, False)
        Ph = Th if cfg.same_dict else eval_dict(S, cfg.diff_E, cfg.diff_sin)
        return Th, Ph

    def feed1(self, buf, g0, n):
        new = self._samples(buf, g0, n)
        if new is None:
            return
        S = self._rows(new)
        if S is None:
            return
        Th, Ph = self._dicts(S)
        D1 = S[1:-1] - S[:-2]
        D2 = S[2:] - S[:-2]
        sums = pass1_sums(Th[:-2], Th[1:-1], Ph[:-2], Ph[1:-1], D1, D2,
                          self.cfg.pairs, same_dict=self.cfg.same_dict)
        add_into(self.acc1, sums)
        self.nrows += D1.shape[0]

    def feed2(self, buf, g0, n, gend):
        new = self._samples(buf, g0, n)
        if new is None:
            return
        S = self._rows(new)
        if S is None:
            return
        cfg = self.cfg
        Th, Ph = self._dicts(S)
        pc = cfg.drift_variants[cfg.primary]
        Thp = Th[:, pc]
        D1 = S[1:-1] - S[:-2]
        a1, at = self.alpha
        add_into(self.acc2, pass2_sums(Thp[:-2], Thp[1:-1], Ph[:-2], D1, a1, at,
                                       self.dt, cfg.pairs))
        if self.track_pass2_ck:
            for c, L in enumerate(self.ck_steps):
                if gend <= L:
                    a1c, atc = self.alpha_ck[c]
                    add_into(self.acc2_ck[c], pass2_sums(Thp[:-2], Thp[1:-1], Ph[:-2], D1,
                                                         a1c, atc, self.dt, cfg.pairs))

    def snapshot1(self):
        self.snap1.append({k: v.copy() for k, v in self.acc1.items()})


def _drift_all_variants(cfg, acc, dt):
    return {var: estimate_drift(acc, dt, cfg.lam_drift, cols)
            for var, cols in cfg.drift_variants.items()}


def _simulate(cfg, seed, levels, feed, ck_steps):
    """Run EM for the whole trajectory, calling feed(level, buf, g0, n, gend) per chunk."""
    nb_seed(seed)
    x = nb_normals(cfg.d)        # initial condition ~ N(0, I) (paper Sec. 7)
    x0 = x.copy()
    for lv in levels:
        lv.tail = x0[None, :].copy()
    L = int(round(cfg.T / cfg.h))
    buf = np.empty((CHUNK, cfg.d))
    bounds = sorted(set([s for s in ck_steps if 0 < s < L] + [L]))
    g0 = 0
    bi = 0
    while g0 < L:
        gend = min(g0 + CHUNK, bounds[bi])
        n = gend - g0
        cfg.kernel(x, n, cfg.h, buf)
        if not np.all(np.isfinite(buf[n - 1])):
            raise FloatingPointError(f"non-finite state at step {gend}")
        for lv in levels:
            feed(lv, buf, g0, n, gend)
        g0 = gend
        if g0 == bounds[bi]:
            yield g0
            bi += 1
    return


def run_trajectory(cfg, traj_id, T_override=None):
    """Returns a dict of numpy arrays with all estimates for one trajectory."""
    if T_override is not None:
        import copy
        cfg = copy.copy(cfg)
        cfg.T = float(T_override)
    seed = cfg.seed_base + int(traj_id)
    ck_T = [t for t in cfg.T_checkpoints if t <= cfg.T + 1e-9]
    ck_steps = [int(round(t / cfg.h)) for t in ck_T]
    fixed = {cfg.fixed_drift_m, cfg.fixed_diff_m}
    levels = []
    for m in cfg.ms:
        is_fixed = int(m) in fixed
        levels.append(Level(m, cfg.h, cfg, ck_steps if is_fixed else None,
                            track_pass2_ck=(int(m) == cfg.fixed_diff_m)))

    # ---------------- pass 1 ----------------
    for gstop in _simulate(cfg, seed, levels, lambda lv, b, g0, n, ge: lv.feed1(b, g0, n), ck_steps):
        if gstop in ck_steps:
            for lv in levels:
                if lv.ck_steps:
                    lv.snapshot1()

    out = {"dts": cfg.dts.copy(), "nrows": np.array([lv.nrows for lv in levels])}
    drift = {}
    for li, lv in enumerate(levels):
        res = _drift_all_variants(cfg, lv.acc1, lv.dt)
        for var, d in res.items():
            for meth, a in d.items():
                drift.setdefault((var, meth), []).append(a)
        p = res[cfg.primary]
        lv.alpha = (p["FD1"], p["Trap"])
        if lv.track_pass2_ck:
            for snap in lv.snap1:
                pc = cfg.drift_variants[cfg.primary]
                e = estimate_drift(snap, lv.dt, cfg.lam_drift, pc)
                lv.alpha_ck.append((e["FD1"], e["Trap"]))
                lv.acc2_ck.append({})
    for (var, meth), arrs in drift.items():
        out[f"drift__{var}__{meth}"] = np.stack(arrs)

    # T-dependence of drift at the fixed drift level (pass-1 snapshots)
    lvd = levels[[int(m) for m in cfg.ms].index(cfg.fixed_drift_m)]
    for c, snap in enumerate(lvd.snap1):
        res = _drift_all_variants(cfg, snap, lvd.dt)
        for var, d in res.items():
            for meth, a in d.items():
                out.setdefault(f"driftT__{var}__{meth}", []).append(a)
    for k in [k for k in out if k.startswith("driftT__")]:
        out[k] = np.stack(out[k])
    out["T_ck"] = np.array(ck_T, dtype=float)

    # tails of pass 1 (last samples of each level) for the determinism check
    tails1 = [lv.tail.copy() for lv in levels]

    # ---------------- pass 2 ----------------
    for lv in levels:
        lv.tail = None
    for _ in _simulate(cfg, seed, levels, lambda lv, b, g0, n, ge: lv.feed2(b, g0, n, ge), ck_steps):
        pass
    for lv, t1 in zip(levels, tails1):
        if not np.array_equal(lv.tail, t1):
            raise RuntimeError("pass 2 did not reproduce pass 1 path")

    diff = {}
    for lv in levels:
        for var, lam in cfg.diff_lams.items():
            res = estimate_diffusion(lv.acc1, lv.acc2, lv.dt, lam)
            for meth, b in res.items():
                diff.setdefault((var, meth), []).append(b)
    for (var, meth), arrs in diff.items():
        out[f"diff__{var}__{meth}"] = np.stack(arrs)

    lvs = levels[[int(m) for m in cfg.ms].index(cfg.fixed_diff_m)]
    for c, snap in enumerate(lvs.snap1):
        for var, lam in cfg.diff_lams.items():
            res = estimate_diffusion(snap, lvs.acc2_ck[c], lvs.dt, lam)
            for meth, b in res.items():
                out.setdefault(f"diffT__{var}__{meth}", []).append(b)
    for k in [k for k in out if k.startswith("diffT__")]:
        out[k] = np.stack(out[k])
    return out
