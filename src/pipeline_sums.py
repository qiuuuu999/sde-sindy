"""Streaming pipeline that saves the per-trajectory regression sums (normal-
equation matrices and targets) instead of solved coefficients, so that any
sparse solver / model-selection rule / resampling scheme can be applied later
without re-simulating.

Same simulation as pipeline.py (same seeds, Euler-Maruyama kernels, sampling
levels, two passes).  Differences:
  * sums are kept separately for K contiguous time blocks of the trajectory
    (for cross-validation and block resampling; full sums = block sums added);
  * only the primary drift dictionary is accumulated (Lorenz: degree 4);
  * no T checkpoints;
  * pass 2 (Drift-Sub and trapezoidal diffusion, which need the trajectory's
    own drift estimate) is streamed twice: with the STLSQ drift of the
    original reproduction and with the MIOSR drift, each from the same
    trajectory and Delta t.
  * a few scalar cross moments of the targets are kept (for an information-
    criterion alternative to CV; not used by the default selection).
"""
import copy

import numpy as np

from estimators import pass1_sums, pass2_sums, add_into, estimate_drift, pair_products
from pipeline import Level, _simulate
import fit_miosr


def _restrict_cfg(cfg):
    c = copy.copy(cfg)
    pc = cfg.drift_variants[cfg.primary]
    c.drift_E = cfg.drift_E[pc]
    c.drift_variants = {"main": np.arange(len(pc))}
    c.primary = "main"
    return c


def _moments1(D1, D2, pairs):
    q1 = pair_products(D1, pairs)
    q2 = pair_products(D2, pairs)
    return {"S11": D1.T @ D1, "S12": D1.T @ D2, "S22": D2.T @ D2,
            "QQ11": q1.T @ q1, "QQ12": q1.T @ q2, "QQ22": q2.T @ q2}


class SumLevel(Level):
    def __init__(self, m, h, cfg):
        super().__init__(m, h, cfg)
        self.blocks1, self.blocks2 = [], []
        self.alphas = {}            # tag -> (alpha_FD1, alpha_Trap)
        self.pilot = None           # diffusion pilot for the robust-PASTIS sums (pastis mode)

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
        sums.update(_moments1(D1, D2, self.cfg.pairs))
        sums["nrows"] = np.array(float(D1.shape[0]))
        add_into(self.acc1, sums)

    def feed2(self, buf, g0, n, gend):
        new = self._samples(buf, g0, n)
        if new is None:
            return
        S = self._rows(new)
        if S is None:
            return
        Th, Ph = self._dicts(S)
        D1 = S[1:-1] - S[:-2]
        for tag, (a1, at) in self.alphas.items():
            p2 = pass2_sums(Th[:-2], Th[1:-1], Ph[:-2], D1, a1, at, self.dt, self.cfg.pairs)
            r = D1 - self.dt * (Th[:-2] @ a1)
            s = D1 - 0.5 * self.dt * ((Th[:-2] + Th[1:-1]) @ at)
            qr, qs = pair_products(r, self.cfg.pairs), pair_products(s, self.cfg.pairs)
            add_into(self.acc2, {f"Rds_{tag}": p2["Rds"], f"Rtr_{tag}": p2["Rtr"],
                                 f"RR_{tag}": qr.T @ qr, f"SS_{tag}": qs.T @ qs})
        if self.pilot is not None:
            add_into(self.acc2, variance_grams(Th[:-2], Ph[:-2], self.pilot, self.cfg,
                                               self.alphas["pastis"][0], self.dt))

    def close_block(self, which):
        if which == 1:
            self.blocks1.append(self.acc1)
            self.acc1 = {}
        else:
            self.blocks2.append(self.acc2)
            self.acc2 = {}


def diffusion_pilot(full, dt, cfg):
    """Rough, truth-free shape of the noise variance, for the heteroscedasticity-
    robust PASTIS variant: FD2 diffusion, plain least squares on the diffusion
    terms of degree <= half the dictionary's maximum degree; a_ii floored at
    0.1 x its data mean."""
    deg = cfg.diff_E.sum(1)
    idx = np.flatnonzero(deg <= deg.max() // 2)
    Gp = full["Gp"][np.ix_(idx, idx)]
    rhs = ((4 * full["Q1"] - full["Q2"]) / (4 * dt))[idx]
    try:
        beta = np.linalg.solve(Gp, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(Gp, rhs, rcond=None)[0]
    N = float(full["nrows"])
    mean_sig = full["Gp"][0, idx] @ beta / N          # dictionary term 0 is the constant 1
    diag = [cfg.pairs.index((i, i)) for i in range(cfg.d)]
    floor = 0.1 * 2 * mean_sig[diag]
    return {"idx": idx, "beta": beta, "floor": floor}


def variance_grams(T0, P0, pilot, cfg, alpha=None, dt=None):
    """Hd[i] = T0^T diag(u_i) T0 (drift component i, u_i = a_ii) and
    Hq[c] = P0^T diag(u_c) P0 (diffusion pair c = (i, j), u_c = a_ii a_jj + a_ij^2),
    with a = 2 Sigma_pilot.  u is proportional to the conditional variance of
    each target (Gaussian increments with covariance a dt); the scale is fixed
    later from s^2.  Hqb: same with the drift mean b dt of the increments kept
    (FD1 / FD2 diffusion targets, b = the trajectory's PASTIS FD1 drift):
    Var(dX_i dX_j)/dt^2 = a_ii a_jj + a_ij^2 + dt (a_ii b_j^2 + a_jj b_i^2 + 2 a_ij b_i b_j)."""
    a = 2 * (P0[:, pilot["idx"]] @ pilot["beta"])          # (n, P)
    aii = [np.maximum(a[:, cfg.pairs.index((i, i))], pilot["floor"][i]) for i in range(cfg.d)]
    Hd = np.stack([(T0 * u[:, None]).T @ T0 for u in aii])
    # off-diagonal pilot entries clipped to |a_ij| <= sqrt(a_ii a_jj) (a positive
    # semidefinite 2x2 block), so that every weight below is >= 0
    aij = [aii[i] if i == j else np.clip(a[:, c], -np.sqrt(aii[i] * aii[j]), np.sqrt(aii[i] * aii[j]))
           for c, (i, j) in enumerate(cfg.pairs)]
    uq = [aii[i] * aii[j] + aij[c] ** 2 for c, (i, j) in enumerate(cfg.pairs)]
    Hq = np.stack([(P0 * u[:, None]).T @ P0 for u in uq])
    out = {"Hd": Hd, "Hq": Hq}
    if alpha is not None:
        bh = T0 @ alpha                                     # (n, d)
        ub = [u + dt * (aii[i] * bh[:, j] ** 2 + aii[j] * bh[:, i] ** 2
                        + 2 * aij[c] * bh[:, i] * bh[:, j])
              for c, ((i, j), u) in enumerate(zip(cfg.pairs, uq))]
        out["Hqb"] = np.stack([(P0 * u[:, None]).T @ P0 for u in ub])
    return out


def block_bounds(cfg, K):
    L = int(round(cfg.T / cfg.h))
    return [int(round(L * j / K)) for j in range(1, K)]


def run_trajectory_sums(cfg, traj_id, K=5, kmax=10, drift_select="cv"):
    """Returns (arrays dict to save, info dict).

    drift_select: how the drift feeding pass 2 is chosen.
      "cv"     (Oct 13): STLSQ drift and MIOSR drift with k by blocked CV,
               pass-2 tags "stlsq" and "miosr";
      "pastis" (Oct 19): MIOSR drift with k by PASTIS (p = 0.001), tag "pastis" only.
    """
    cfg = _restrict_cfg(cfg)
    seed = cfg.seed_base + int(traj_id)
    bnds = block_bounds(cfg, K)
    levels = [SumLevel(m, cfg.h, cfg) for m in cfg.ms]

    for _ in _simulate(cfg, seed, levels, lambda lv, b, g0, n, ge: lv.feed1(b, g0, n), bnds):
        for lv in levels:
            lv.close_block(1)

    # drift estimates feeding pass 2: STLSQ as in the original reproduction,
    # and MIOSR (CV-selected k) for FD1 and Trap; or MIOSR with PASTIS k only
    drift_info = {}
    for li, lv in enumerate(levels):
        if drift_select == "pastis":
            import fit_pastis
            n0 = cfg.drift_E.shape[0] * cfg.d
            mi = {}
            for meth in ("FD1", "Trap"):
                mi[meth], info = fit_pastis.fit_drift_for_pass2(lv.blocks1, lv.dt, meth, n0)
                drift_info[(li, meth)] = info
            lv.alphas = {"pastis": (mi["FD1"], mi["Trap"])}
            full = {}
            for blk in lv.blocks1:
                add_into(full, blk)
            lv.pilot = diffusion_pilot(full, lv.dt, cfg)
            continue
        full = {}
        for blk in lv.blocks1:
            add_into(full, blk)
        st = estimate_drift(full, lv.dt, cfg.lam_drift)
        mi = {}
        for meth in ("FD1", "Trap"):
            mi[meth], info = fit_miosr.fit_drift(lv.blocks1, lv.dt, meth, kmax)
            drift_info[(li, meth)] = info
        lv.alphas = {"stlsq": (st["FD1"], st["Trap"]), "miosr": (mi["FD1"], mi["Trap"])}

    tails1 = [lv.tail.copy() for lv in levels]
    for lv in levels:
        lv.tail = None
    for _ in _simulate(cfg, seed, levels, lambda lv, b, g0, n, ge: lv.feed2(b, g0, n, ge), bnds):
        for lv in levels:
            lv.close_block(2)
    for lv, t1 in zip(levels, tails1):
        if not np.array_equal(lv.tail, t1):
            raise RuntimeError("pass 2 did not reproduce pass 1 path")

    out = {"dts": cfg.dts.copy(), "K": np.array(K), "same_dict": np.array(cfg.same_dict)}
    keys1 = levels[0].blocks1[0].keys()
    for key in keys1:
        out[key] = np.stack([np.stack([b[key] for b in lv.blocks1]) for lv in levels])
    for key in levels[0].blocks2[0].keys():
        out[key] = np.stack([np.stack([b[key] for b in lv.blocks2]) for lv in levels])
    for tag in levels[0].alphas:
        out[f"alpha_{tag}_FD1"] = np.stack([lv.alphas[tag][0] for lv in levels])
        out[f"alpha_{tag}_Trap"] = np.stack([lv.alphas[tag][1] for lv in levels])
    if levels[0].pilot is not None:        # "alpha_" prefix: not a sum (skipped when summing)
        out["alpha_pilot_diff"] = np.stack([lv.pilot["beta"] for lv in levels])
    if cfg.same_dict:                      # Gp, Mp are copies of G, M
        for k in ("Gp", "Mp"):
            out.pop(k, None)
    return pack(out), drift_info


# --- storage: symmetric Gram matrices are stored as packed upper triangles ---
SYM = ("G", "Gp", "S11", "S22", "QQ11", "QQ22")


def pack(out):
    for k in SYM:
        if k in out and not k.startswith(("RR_", "SS_")):
            p = out[k].shape[-1]
            iu = np.triu_indices(p)
            out[k + "_tri"] = out.pop(k)[..., iu[0], iu[1]]
    return out


def unpack(z):
    """npz/dict -> dict with full matrices; Gp/Mp restored when same_dict."""
    out = {k: z[k] for k in (z.files if hasattr(z, "files") else z.keys())}
    for k in [k for k in out if k.endswith("_tri")]:
        tri = out.pop(k)
        n = tri.shape[-1]
        p = int(round((np.sqrt(8 * n + 1) - 1) / 2))
        iu = np.triu_indices(p)
        M = np.zeros(tri.shape[:-1] + (p, p))
        M[..., iu[0], iu[1]] = tri
        M[..., iu[1], iu[0]] = tri
        out[k[:-4]] = M
    if bool(out["same_dict"]):
        out["Gp"], out["Mp"] = out["G"], out["M"]
    return out
