"""Phase 1 correctness gate for the weak form (Oct 24 2026).

  python weakform_checks.py identity   --system double_well --traj 459
  python weakform_checks.py degeneracy --system double_well --traj 459
  python weakform_checks.py pooled     --system vdp [--trajs 0-999] [--tag rows1000]

identity   : weights = dictionary (Theta0 instead of the bumps) must give exactly the
             strong-form sums and the strong-form full-library fits (FD1, FD2, Trap, DS).
degeneracy : the "sum over all n of psi(X_{n+1}) - psi(X_n)" generator form with bump
             observables and no weight telescopes; shows what that does to the fit.
pooled     : rows summed over many trajectories, full library, plain least squares,
             for every dt and estimator; the strong form from the saved sums of the SAME
             trajectories for comparison.  Bias table at the finest dt, error vs dt,
             fitted slopes.

Outputs: results/weakform/phase1_*.csv / .md, figures/weakform/<system>_order.png
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import glob
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import weakform as wf  # noqa: E402
from systems import SYSTEMS, eval_dict  # noqa: E402
from pipeline_sums import _restrict_cfg, unpack  # noqa: E402
from truth import true_drift, true_diffusion  # noqa: E402
from run_weakform import get_grid, parse_range  # noqa: E402

RES = os.path.join(HERE, "results", "weakform")
FIG = os.path.join(HERE, "figures", "weakform")
STRONG_SUMS = os.path.join(HERE, "results", "sums", "pastis")
DRIFT_W = {"WF1": "FD1", "WF2": "FD2", "WTr": "Trap"}
DIFF_W = {"WF1": "FD1", "WF2": "FD2", "WDS": "DS", "WTr": "Trap"}


def truths(system):
    cfg = _restrict_cfg(SYSTEMS[system])
    return {"drift": true_drift(system, cfg.drift_E), "diff": true_diffusion(system, cfg.diff_E, cfg.pairs)}


def strong_systems(full, dt, target, meth):
    """Strong-form square systems (A, B) with instrument Theta0 (estimators.py)."""
    G, M, Gp, Mp = full["G"], full["M"], full["Gp"], full["Mp"]
    if target == "drift":
        return {"FD1": (G, full["B1"] / dt), "FD2": (G, (4 * full["B1"] - full["B2"]) / (2 * dt)),
                "Trap": (0.5 * (G + M), full["B1"] / dt)}[meth]
    return {"FD1": (Gp, full["Q1"] / (2 * dt)), "FD2": (Gp, (4 * full["Q1"] - full["Q2"]) / (4 * dt)),
            "DS": (Gp, full["Rds_pastis"] / (2 * dt)), "Trap": (Gp + Mp, full["Rtr_pastis"] / dt)}[meth]


def solve_sq(A, B):
    d = np.sqrt(np.abs(np.diag(A)))
    d[d == 0] = 1
    return np.linalg.solve(A / d[:, None] / d[None, :], B / d[:, None]) / d[:, None]


# ---------------------------------------------------------------------------
def identity(system, traj, levels):
    cfg = _restrict_cfg(SYSTEMS[system])
    z = unpack(np.load(os.path.join(STRONG_SUMS, system, f"traj_{traj:04d}.npz")))
    Ss = wf.simulate_levels(cfg, traj, levels=levels)
    rows = []
    for li, S in zip(levels, Ss):
        dt = float(cfg.dts[li])
        full = {k: z[k][li].sum(0) for k in z if np.ndim(z[k]) >= 2 and k != "dts"
                and not k.startswith("alpha_")}
        L = wf.LevelData(S, dt, cfg, None, weights="dict")
        R = wf.rows_pass1(L, with_cov=False)
        # pass 2 with the SAME drift that fed the strong sums (strong PASTIS FD1 / Trap)
        R.update(wf.rows_pass2(L, z["alpha_pastis_FD1"][li], z["alpha_pastis_Trap"][li]))
        for a, b in (("A0", "G"), ("A1", "M"), ("B1", "B1"), ("B2", "B2"), ("Ap0", "Gp"),
                     ("Ap1", "Mp"), ("Q1", "Q1"), ("Q2", "Q2"), ("Rds", "Rds_pastis"),
                     ("Rtr", "Rtr_pastis")):
            rows.append(dict(level=li, dt=dt, kind="sums", what=f"{a} vs strong {b}",
                             max_rel_diff=np.abs(R[a] - full[b]).max() / np.abs(full[b]).max()))
        for target, mp in (("drift", DRIFT_W), ("diff", DIFF_W)):
            for wm, sm in mp.items():
                A, B = wf.systems_of(R, dt, target, wm)
                cw = np.stack([wf.lstsq_full(A, B[:, c]) for c in range(B.shape[1])], axis=1)
                cs = solve_sq(*strong_systems(full, dt, target, sm))
                rows.append(dict(level=li, dt=dt, kind="coef", what=f"{target} {wm} vs {sm}",
                                 max_rel_diff=np.abs(cw - cs).max() / np.abs(cs).max()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"phase1_identity_{system}.csv"), index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
    return df


# ---------------------------------------------------------------------------
def degeneracy(system, traj, li=0):
    """Generator form summed over all n with bump observables psi_k (no weight):
    rows  y_k = sum_n [psi_k(X_{n+1}) - psi_k(X_n)] / dt  =  (psi_k(X_N) - psi_k(X_0)) / dt
          M_k = [sum_n psi_k'(X_n) theta(X_n),  sum_n psi_k''(X_n) phi(X_n)]   (L psi = b psi' + Sigma psi'')
    1-d only (double well)."""
    cfg = _restrict_cfg(SYSTEMS[system])
    assert cfg.d == 1
    grid = get_grid(system, "main")
    S = wf.simulate_levels(cfg, traj, levels=[li])[0]
    dt = float(cfg.dts[li])
    c, h = grid.centers[0], grid.widths[0]
    X0, X1 = S[:-2, 0], S[1:-1, 0]
    M1 = np.zeros((len(c), cfg.drift_E.shape[0]))
    M2 = np.zeros((len(c), cfg.diff_E.shape[0]))
    y = np.zeros(len(c))
    for i0 in range(0, len(X0), wf.CHUNK):
        x0, x1 = X0[i0:i0 + wf.CHUNK], X1[i0:i0 + wf.CHUNK]
        u = (x0[:, None] - c[None, :]) / h
        g = np.exp(-0.5 * u ** 2)
        g1 = -u / h * g
        g2 = (u ** 2 - 1) / h ** 2 * g
        Th = eval_dict(x0[:, None].copy(), cfg.drift_E, False)
        M1 += g1.T @ Th
        M2 += g2.T @ Th
        y += (np.exp(-0.5 * ((x1[:, None] - c[None, :]) / h) ** 2) - g).sum(0) / dt
    tr = truths(system)
    ct = np.concatenate([tr["drift"][:, 0], tr["diff"][:, 0]])
    M = np.concatenate([M1, M2], axis=1)
    sv = np.linalg.svd(M / np.linalg.norm(M, axis=0), compute_uv=False)
    sol = np.linalg.lstsq(M, y, rcond=None)[0]
    lines = [
        f"# Phase 1 (a0): the summed generator form with bump observables is degenerate ({system}, traj {traj}, dt = {dt})",
        "",
        "Rows: y_k = sum_n [psi_k(X_{n+1}) - psi_k(X_n)]/dt, regressors sum_n [psi_k' theta, psi_k'' phi](X_n).",
        f"The target telescopes: max_k |y_k - (psi_k(X_N) - psi_k(X_0))/dt| = "
        f"{np.abs(y - (np.exp(-0.5*((S[-2,0]-c)/h)**2) - np.exp(-0.5*((S[0,0]-c)/h)**2))/dt).max():.2e}.",
        "",
        f"- ||y|| = {np.linalg.norm(y):.3g}, while the drift part alone of the true model gives "
        f"||M_b b_true|| = {np.linalg.norm(M1 @ tr['drift'][:, 0]):.3g} and the diffusion part "
        f"||M_S S_true|| = {np.linalg.norm(M2 @ tr['diff'][:, 0]):.3g}: the two cancel "
        f"(||M c_true - y|| = {np.linalg.norm(M @ ct - y):.3g}).",
        f"- The zero model fits these rows better than the truth; the misfit grows linearly in the scale lambda of the true model "
        f"(the truth's misfit is the martingale noise sum_n psi' sigma dW / dt): ||M (lambda c_true) - y|| = "
        + ", ".join(f"{np.linalg.norm(M @ (lam * ct) - y):.3g} (lambda = {lam})" for lam in (0, 0.5, 1, 2)) + ".",
        f"- Plain least squares on these rows: coefficient error ||c_hat - c_true|| / ||c_true|| = "
        f"{np.linalg.norm(sol - ct) / np.linalg.norm(ct):.3g}; "
        f"singular values of the column-normalised M span {sv[0]:.2g} ... {sv[-1]:.2g}.",
        "",
        "So with one long stationary trajectory these rows only say 'the data are stationary'",
        "(sum_n L psi(X_n) ~ 0, a homogeneous equation): least squares is pulled to c = 0, and even",
        "a normalised version could not fix the overall scale of (b, Sigma) (nor, in 1-d, Sigma given",
        "the stationary density). The paper avoids this by putting the test function on the left",
        "point as a weight and keeping the increment as the observable (rows sum_n K_j(X_n) dX_n).",
    ]
    txt = "\n".join(lines)
    with open(os.path.join(RES, f"phase1_degeneracy_{system}.md"), "w") as f:
        f.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------------------
def restricted(A, B, T, weak):
    """Least squares on the TRUE support (diagnostic only: uses the truth to pick the
    terms, never part of the method).  weak: A is K x p rows; else square strong system."""
    out = np.zeros(T.shape)
    for c in range(T.shape[1]):
        S = np.flatnonzero(T[:, c])
        if S.size == 0:
            continue
        if weak:
            out[S, c] = wf.lstsq_full(A[:, S], B[:, c])
        else:                           # min (b - A v)^T G^-1 (b - A v) on S with G = A (FD/DS) ~ exact LS
            import miosr_select as ms
            out[:, c] = ms.restricted_fit(A, B[:, c], A if np.allclose(A, A.T) else _G[0], S)
    return out


_G = [None]


def pooled_weak(system, src, trajs):
    cfg = _restrict_cfg(SYSTEMS[system])
    tr = truths(system)
    L = len(cfg.ms)
    acc = [dict() for _ in range(L)]
    n = np.zeros(L, int)
    for t in trajs:
        for li in range(L):
            f = os.path.join(src, system, f"traj_{t:04d}_L{li:02d}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            n[li] += 1
            for k in ("A0", "A1", "B1", "B2", "Ap0", "Ap1", "Q1", "Q2", "Rds", "Rtr", "N"):
                v = z[f"rows__{k}"]
                acc[li][k] = acc[li][k] + v if k in acc[li] else v.astype(float).copy()
    out = {}
    for li in range(L):
        if n[li] == 0:
            continue
        dt = float(cfg.dts[li])
        for target, mp in (("drift", DRIFT_W), ("diff", DIFF_W)):
            for wm in mp:
                A, B = wf.systems_of(acc[li], dt, target, wm)
                out[(target, wm, li)] = np.stack([wf.lstsq_full(A, B[:, c]) for c in range(B.shape[1])], axis=1)
                out[("true", target, wm, li)] = restricted(A, B, tr[target], True)
                out[("cond", target, wm, li)] = np.linalg.cond(A / np.linalg.norm(A, axis=0))
    return out, n


def pooled_strong(system, trajs):
    cfg = _restrict_cfg(SYSTEMS[system])
    tr = truths(system)
    acc = None
    for t in trajs:
        z = unpack(np.load(os.path.join(STRONG_SUMS, system, f"traj_{t:04d}.npz")))
        keys = ("G", "M", "B1", "B2", "Gp", "Mp", "Q1", "Q2", "Rds_pastis", "Rtr_pastis")
        s = {k: z[k].sum(1) for k in keys}
        acc = s if acc is None else {k: acc[k] + s[k] for k in keys}
    out = {}
    for li in range(len(cfg.ms)):
        dt = float(cfg.dts[li])
        full = {k: acc[k][li] for k in acc}
        for target, mp in (("drift", DRIFT_W), ("diff", DIFF_W)):
            for sm in mp.values():
                A, B = strong_systems(full, dt, target, sm)
                out[(target, sm, li)] = solve_sq(A, B)
                _G[0] = full["G"] if target == "drift" else full["Gp"]
                out[("true", target, sm, li)] = restricted(A, B, tr[target], False)
                G = _G[0]
                dg = np.sqrt(np.diag(G))
                out[("cond", target, sm, li)] = np.sqrt(np.linalg.cond(G / dg[:, None] / dg[None, :]))
    return out


def slope(dts, err, lo, hi):
    m = (dts >= lo * (1 - 1e-9)) & (dts <= hi * (1 + 1e-9)) & np.isfinite(err) & (err > 0)
    if m.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(dts[m]), np.log(err[m]), 1)[0])


def pooled(system, trajs, src, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_tables_pastis import names
    cfg = _restrict_cfg(SYSTEMS[system])
    dts = cfg.dts
    tr = truths(system)
    W, n = pooled_weak(system, src, trajs)
    used = [t for t in trajs if any(os.path.exists(os.path.join(src, system, f"traj_{t:04d}_L{li:02d}.npz"))
                                    for li in range(len(dts)))]
    St = pooled_strong(system, used)
    rows = []
    for target, mp in (("drift", DRIFT_W), ("diff", DIFF_W)):
        T = tr[target]
        for wm, sm in mp.items():
            for li, dt in enumerate(dts):
                for form, key, D in (("weak", wm, W), ("strong", sm, St)):
                    if (target, key, li) not in D:
                        continue
                    est, et = D[(target, key, li)], D[("true", target, key, li)]
                    rows.append(dict(system=system, target=target, pair=f"{wm}/{sm}", form=form,
                                     estimator=key, dt=dt, n_traj=int(n[li]) if form == "weak" else len(used),
                                     rel_err=np.linalg.norm(est - T) / np.linalg.norm(T),
                                     rel_err_true_support=np.linalg.norm(et - T) / np.linalg.norm(T),
                                     cond=D[("cond", target, key, li)]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"phase1_pooled_{tag}_{system}.csv"), index=False)

    # bias table at the finest dt: coefficients of the true terms and the largest other terms
    li = min(l for (t_, m_, l) in [k for k in W if len(k) == 3])
    lines = [f"# Phase 1 (b): pooled full-library least squares, {system}, dt = {dts[li]}, "
             f"{int(n[li])} trajectories (weak) / {len(used)} (strong)", ""]
    for target, mp in (("drift", DRIFT_W), ("diff", DIFF_W)):
        T = tr[target]
        nm = names(system, target)
        cols = [f"b{i+1}" for i in range(cfg.d)] if target == "drift" else [f"Σ{i+1}{j+1}" for (i, j) in cfg.pairs]
        for c, cn in enumerate(cols):
            true_idx = np.flatnonzero(T[:, c])
            lines.append(f"## {target} {cn}")
            lines.append("")
            lines.append("| term | true | " + " | ".join(f"{wm} (weak) | {sm} (strong)" for wm, sm in mp.items()) + " |")
            lines.append("|---|---|" + "---|---|" * len(mp))
            show = list(true_idx)
            others = [j for j in np.argsort(-np.abs(W[(target, "WF2", li)][:, c])) if j not in show][:3]
            for j in show + others:
                vals = []
                for wm, sm in mp.items():
                    vals += [f"{W[(target, wm, li)][j, c]:+.4g}", f"{St[(target, sm, li)][j, c]:+.4g}"]
                lines.append(f"| {nm[j]} | {T[j, c]:+.4g} | " + " | ".join(vals) + " |")
            errs = []
            for wm, sm in mp.items():
                ew = np.linalg.norm(W[(target, wm, li)][:, c] - T[:, c]) / np.linalg.norm(T[:, c]) if np.any(T[:, c]) else np.linalg.norm(W[(target, wm, li)][:, c])
                es = np.linalg.norm(St[(target, sm, li)][:, c] - T[:, c]) / np.linalg.norm(T[:, c]) if np.any(T[:, c]) else np.linalg.norm(St[(target, sm, li)][:, c])
                errs += [f"{ew:.2e}", f"{es:.2e}"]
            lines.append("| rel. error (column) | | " + " | ".join(errs) + " |")
            lines.append("")
    with open(os.path.join(RES, f"phase1_bias_{tag}_{system}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # slopes: over the widest coarse-dt range [dt_lo, dt_max] on which the strong FD2
    # (else Trap) true-support error itself has slope 1.6 ... 2.4 (>= 3 points)
    srow = []
    for target, mp in (("drift", DRIFT_W), ("diff", DIFF_W)):
        sub = df[df.target == target]
        lo, ref_est = None, None
        for ref in ("FD2", "Trap"):
            g = sub[(sub.form == "strong") & (sub.estimator == ref)].sort_values("dt")
            x, e = g.dt.values, g.rel_err_true_support.values
            for i0 in range(len(x) - 3, -1, -1):
                sl_ = slope(x, e, x[i0], x[-1])
                if 1.6 <= sl_ <= 2.4:
                    lo, ref_est = x[i0], ref
            if lo is not None:
                break
        flag = "order-2 range of strong " + ref_est if lo is not None else "no order-2 range: 4 coarsest dt"
        if lo is None:
            lo = np.sort(sub.dt.unique())[-4]
        hi = sub.dt.max()
        for (form, est), g in sub.groupby(["form", "estimator"]):
            g = g.sort_values("dt")
            srow.append(dict(system=system, target=target, form=form, estimator=est, dt_lo=lo, dt_hi=hi,
                             range=flag, n_dt=int(((g.dt >= lo) & (g.dt <= hi)).sum()),
                             slope_true_support=slope(g.dt.values, g.rel_err_true_support.values, lo, hi),
                             slope_full_library=slope(g.dt.values, g.rel_err.values, lo, hi)))
    sl = pd.DataFrame(srow)
    sl.to_csv(os.path.join(RES, f"phase1_slopes_{tag}_{system}.csv"), index=False)
    print(sl.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    colors = {"FD1": "#1f77b4", "FD2": "#d62728", "Trap": "#2ca02c", "DS": "#9467bd"}
    for ax, (target, mp), col in zip(axs.flat, (("drift", DRIFT_W), ("diff", DIFF_W)) * 2,
                                     ["rel_err"] * 2 + ["rel_err_true_support"] * 2):
        for wm, sm in mp.items():
            for form, ls, mk in (("strong", "--", "o"), ("weak", "-", "s")):
                g = df[(df.target == target) & (df.form == form) & (df.estimator == (wm if form == "weak" else sm))].sort_values("dt")
                ax.loglog(g.dt, g[col], ls=ls, marker=mk, ms=4, color=colors[sm],
                          label=f"{wm if form == 'weak' else sm} ({form})")
        x = np.array([dts[len(dts) // 2], dts[-1]])
        ref = df[df.target == target][col].median()
        for p_, txt in ((1, "slope 1"), (2, "slope 2")):
            ax.loglog(x, ref * (x / x[0]) ** p_, color="0.6", lw=0.8, ls=":")
            ax.text(x[-1], ref * (x[-1] / x[0]) ** p_, txt, fontsize=8, color="0.4")
        ax.set_xlabel("Δt")
        ax.set_ylabel("relative coefficient error")
        ax.set_title(f"{system} — {target} — " + ("full library" if col == "rel_err" else
                                                  "true support (diagnostic)"))
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{system}_order_{tag}.png"), dpi=130)
    print(open(os.path.join(RES, f"phase1_bias_{tag}_{system}.md")).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["identity", "degeneracy", "pooled"])
    ap.add_argument("--system", required=True)
    ap.add_argument("--traj", type=int, default=459)
    ap.add_argument("--levels", default=None)
    ap.add_argument("--trajs", default="0-999")
    ap.add_argument("--src", default="rows", help="rows (rows-only runs) or a fit variant, e.g. main")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    cfg = SYSTEMS[a.system]
    if a.what == "identity":
        lv = parse_range(a.levels) if a.levels else [0, len(cfg.ms) // 2, len(cfg.ms) - 1]
        identity(a.system, a.traj, lv)
    elif a.what == "degeneracy":
        degeneracy(a.system, a.traj)
    else:
        trajs = parse_range(a.trajs) if a.src == "rows" else \
            __import__("run_weakform").resample_trajs(100)
        pooled(a.system, trajs, os.path.join(RES, a.src), a.tag or a.src)


if __name__ == "__main__":
    main()
