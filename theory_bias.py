"""FD1 bias: theory vs data.

  python theory_bias.py [--tag pastis] [--systems double_well vdp lorenz]

1. Check the closed form of the generator expansion symbolically (src/theory.py).
2. Predicted population coefficients of the FD1 targets vs dt:
     diffusion  Sigma + dt B1 (+ dt^2 B2),   drift  b + dt C1 (+ dt^2 C2)
   = least-squares projection of these functions onto the dictionary over a
   long simulated sample (exact = symbolic coefficients when the function is a
   polynomial inside the dictionary, which is checked; Lorenz's diffusion
   dictionary is in sin(x) monomials, so its polynomial bias is only projected).
3. Compare with the data, per term:
     full-dictionary least-squares FD1 coefficient (no selection), mean +- SE
     over the 100 resampled trajectories; PASTIS-selected and CV-selected
     coefficient (mean when selected, and how often selected).
Outputs: results/pastis/<prefix>_fd1_bias.csv, results/pastis/<pre>fd1_bias.md,
         figures/pastis/<prefix>_fd1_bias_{diff,drift}.png
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import theory  # noqa: E402
from systems import SYSTEMS, eval_dict, nb_seed, nb_normals  # noqa: E402
from pipeline import Level, _simulate  # noqa: E402
from pipeline_sums import _restrict_cfg, unpack  # noqa: E402
import make_tables_pastis as mt  # noqa: E402
import plots  # noqa: E402,F401  (rcParams)

RES = os.path.join(HERE, "results")
SAMPLE = {"double_well": 0.01, "vdp": 0.002, "lorenz": 0.002}   # sampling period of the projection sample


def raw_samples(cfg, traj, m):
    lv = Level(m, cfg.h, cfg)
    got = []

    def feed(lv, buf, g0, n, gend):
        s = lv._samples(buf, g0, n)
        if s is not None:
            got.append(s.copy())

    for _ in _simulate(cfg, cfg.seed_base + traj, [lv], feed, []):
        pass
    nb_seed(cfg.seed_base + traj)
    x0 = nb_normals(cfg.d)
    return np.concatenate([x0[None, :]] + got, axis=0)


def projector(Phi):
    """Least squares onto the dictionary columns: f(samples) -> coefficients."""
    s = 1 / np.linalg.norm(Phi, axis=0)
    Q, R = np.linalg.qr(Phi * s)

    def proj(f):
        return np.linalg.solve(R, Q.T @ f) * s
    return proj


def predicted(system, nsamp_traj=3):
    """{('diff'|'drift', col): (c0, c1, c2) coefficient vectors over the dictionary}."""
    cfg = _restrict_cfg(SYSTEMS[system])
    order = 1 if system == "lorenz" else 2
    X, Sig, Bs, b, Cs = theory.fd1_bias(system, order=order)
    m = int(round(SAMPLE[system] / cfg.h))
    S = np.concatenate([raw_samples(cfg, t, m) for t in range(nsamp_traj)])
    Phi_d = eval_dict(S, cfg.diff_E, cfg.diff_sin)
    Th = eval_dict(S, cfg.drift_E, False)
    proj_d, proj_b = projector(Phi_d), projector(Th)
    out, exact = {}, {}
    for c, (i, j) in enumerate(cfg.pairs):
        fs = [Sig[i, j]] + [B[i, j] for B in Bs]
        out[("diff", c)] = [proj_d(theory.lambdify(f, X)(S)) for f in fs]
        if not cfg.diff_sin:
            try:
                exact[("diff", c)] = [theory.poly_coeffs(f, X, cfg.diff_E) for f in fs]
            except ValueError:
                pass
    for i in range(cfg.d):
        fs = [b[i]] + [C[i] for C in Cs]
        out[("drift", i)] = [proj_b(theory.lambdify(f, X)(S)) for f in fs]
        try:
            exact[("drift", i)] = [theory.poly_coeffs(f, X, cfg.drift_E) for f in fs]
        except (ValueError, sp_error()):
            pass
    # where the bias is a polynomial inside the dictionary, use the exact
    # coefficients (and record how close the sample projection came)
    agree = {}
    for key, ex in exact.items():
        agree[key] = max(np.max(np.abs(p - e)) / max(np.max(np.abs(e)), 1e-12)
                         for p, e in zip(out[key][:2], ex[:2]))
        out[key] = ex
    return out, agree, len(Bs)


def sp_error():
    import sympy
    return sympy.PolynomialError


def _sym(tri):
    n = tri.shape[-1]
    p = int(round((np.sqrt(8 * n + 1) - 1) / 2))
    iu = np.triu_indices(p)
    M = np.zeros(tri.shape[:-1] + (p, p))
    M[..., iu[0], iu[1]] = tri
    M[..., iu[1], iu[0]] = tri
    return M


def full_ls(system, tag, ngroups=10):
    """FD1 full-dictionary least squares (no selection) from every saved trajectory.
    Returns {target: dict(pooled (L, p, ncol), pooled_se, traj_mean, traj_se)}:
    pooled = one fit on the sums of all trajectories (population estimate; SE
    from `ngroups` disjoint pooled groups); traj_mean = mean of the
    single-trajectory fits (what one trajectory gives on average)."""
    import glob
    files = sorted(glob.glob(os.path.join(RES, "sums", tag, system, "traj_*.npz")))
    per = {"diff": [], "drift": []}
    sums = {"diff": [], "drift": []}
    for f in files:
        z = np.load(f)
        dts = z["dts"]
        G = _sym(z["G_tri"].sum(1))
        Gp = _sym(z["Gp_tri"].sum(1)) if "Gp_tri" in z.files else G
        B = z["B1"].sum(1) / dts[:, None, None]
        Q = z["Q1"].sum(1) / (2 * dts[:, None, None])
        for t, (M, r) in (("drift", (G, B)), ("diff", (Gp, Q))):
            sums[t].append((M, r))
            per[t].append(np.stack([_solve(M[li], r[li]) for li in range(len(dts))]))
    out = {}
    for t in per:
        x = np.stack(per[t])
        groups = np.array_split(np.arange(len(files)), min(ngroups, len(files)))
        gfit = []
        for g in groups:
            M = sum(sums[t][i][0] for i in g)
            r = sum(sums[t][i][1] for i in g)
            gfit.append(np.stack([_solve(M[li], r[li]) for li in range(M.shape[0])]))
        M = sum(m for m, _ in sums[t])
        r = sum(v for _, v in sums[t])
        pooled = np.stack([_solve(M[li], r[li]) for li in range(M.shape[0])])
        out[t] = dict(pooled=pooled, pooled_se=np.std(gfit, axis=0, ddof=1) / np.sqrt(ngroups),
                      traj_mean=x.mean(0), traj_se=x.std(0, ddof=1) / np.sqrt(len(x)))
    return out


def _solve(G, B):
    s = 1 / np.sqrt(np.diag(G))
    return np.linalg.solve(G * s[:, None] * s[None, :], B * s[:, None]) * s[:, None]


def pick_terms(sel_freq, truth_col, nmax):
    """Non-true terms selected (PASTIS, FD1) in >= 50% of resamples at some dt."""
    f = sel_freq.max(0)
    f[truth_col != 0] = 0
    idx = [j for j in np.argsort(-f) if f[j] >= 0.5]
    return idx[:nmax]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pastis")
    ap.add_argument("--systems", nargs="+", default=["double_well", "vdp", "lorenz"])
    a = ap.parse_args()
    figdir = os.path.join(HERE, "figures", "pastis")
    os.makedirs(figdir, exist_ok=True)
    pre_all = "" if a.tag == "pastis" else f"{a.tag}_"
    md = ["# FD1 bias: theory vs data", "",
          "Closed form of the generator expansion checked symbolically: " +
          ", ".join(f"{s}: {'OK' if theory.check_closed_form(s) else 'FAILED'}"
                    for s in a.systems), ""]
    for system in a.systems:
        prefix = system if a.tag == "pastis" else f"{a.tag}_{system}"
        P = mt.load_paths(prefix)
        if P is None:
            print("skip", system, "(no paths)")
            continue
        cfg = SYSTEMS[system]
        dts = P["dts"]
        pred, agree, nord = predicted(system)
        ls = full_ls(system, a.tag)
        cv = mt.load_cv(system) if a.tag == "pastis" else None
        rows = []
        for target in ("diff", "drift"):
            tr = mt.truth(system, target)
            nm, cn = mt.names(system, target), mt.col_names(system, target)
            C = mt.rule_coefs(P, target, "FD1", "PASTIS")              # (R, L, p, ncol)
            Cr = mt.rule_coefs(P, target, "FD1", "PASTIS_rob")
            Ccv = cv[(target, "FD1")] if cv is not None else None
            panels = []
            for c in range(tr.shape[1]):
                # terms to plot: chosen by robust PASTIS when available (plain
                # PASTIS also picks pure-noise terms where the noise is heteroscedastic)
                freq = ((Cr if Cr is not None else C)[:, :, :, c] != 0).mean(0)   # (L, p)
                for j in pick_terms(freq, tr[:, c], 4):
                    panels.append((c, j))
                c0, c1 = pred[(target, c)][0], pred[(target, c)][1]
                c2 = pred[(target, c)][2] if nord >= 2 else np.zeros_like(c0)
                for j in range(len(nm)):
                    for li, dt in enumerate(dts):
                        L_ = ls[target]
                        row = dict(system=system, target=target, column=cn[c], term=nm[j],
                                   true=tr[j, c], dt=dt,
                                   pred1=c0[j] + dt * c1[j], pred2=c0[j] + dt * c1[j] + dt ** 2 * c2[j],
                                   pooled=L_["pooled"][li, j, c], pooled_se=L_["pooled_se"][li, j, c],
                                   traj_mean=L_["traj_mean"][li, j, c], traj_se=L_["traj_se"][li, j, c])
                        for lab, A in (("pastis", C), ("rob", Cr), ("cv", Ccv)):
                            if A is None:
                                continue
                            v = A[:, li, j, c]
                            row[f"{lab}_freq"] = np.mean(v != 0)
                            row[f"{lab}_mean_sel"] = v[v != 0].mean() if np.any(v != 0) else np.nan
                        rows.append(row)
            if panels:
                plot_panels(system, target, panels, rows, cn, nm, dts,
                            os.path.join(figdir, f"{prefix}_fd1_bias_{target}.png"))
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(RES, "pastis", f"{prefix}_fd1_bias.csv"), index=False)
        md += [f"## {system}", "",
               "Sample projection vs exact symbolic coefficients (max relative difference, "
               "orders 0-1): " + (", ".join(f"{t} {cn_(system, t, c)}: {v:.1e}"
                                            for (t, c), v in agree.items()) or "n/a (not polynomial)"),
               ""]
        md += summary_md(df, dts)
    with open(os.path.join(RES, "pastis", f"{pre_all}fd1_bias.md"), "w") as f:
        f.write("\n".join(md))
    print("wrote fd1 bias outputs")


def cn_(system, target, c):
    return mt.col_names(system, target)[c]


def summary_md(df, dts):
    """Terms PASTIS picks in >= 50% of FD1 fits at dt ~ 6e-3: prediction vs data."""
    li = int(np.argmin(np.abs(np.log(dts) - np.log(6e-3))))
    dt = dts[li]
    rob = df.rob_freq if "rob_freq" in df else 0 * df.pastis_freq
    g = df[(df["dt"] == dt) & (df.true == 0) & ((df.pastis_freq >= 0.5) | (rob >= 0.5))]
    out = [f"Non-true terms selected in ≥ 50% of FD1 fits at Δt = {dt:g} by PASTIS or robust PASTIS:", "",
           "| target | col | term | PASTIS freq | robust freq | mean coef (PASTIS) | full LS pooled ± SE | "
           "full LS, mean of 1-traj fits | predicted (1st order) | predicted (2nd) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in g.sort_values(["target", "column", "pastis_freq"], ascending=[True, True, False]).iterrows():
        rf = f"{100 * r.rob_freq:.0f}%" if "rob_freq" in r else "—"
        out.append(f"| {r.target} | {r.column} | {r.term} | {100 * r.pastis_freq:.0f}% | {rf} | "
                   f"{r.pastis_mean_sel:+.3g} | {r.pooled:+.3g} ± {r.pooled_se:.1g} | {r.traj_mean:+.3g} | "
                   f"{r.pred1:+.3g} | {r.pred2:+.3g} |")
    if g.empty:
        out.append("| — | | none | | | | | |")
    return out + [""]


def plot_panels(system, target, panels, rows, cn, nm, dts, path):
    df = pd.DataFrame([r for r in rows if r["target"] == target])
    n = len(panels)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(max(3.1 * ncol, 7.5), 2.6 * nrow + 0.9),
                            constrained_layout=True, squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, (c, j) in zip(axs.ravel(), panels):
        h = df[(df.column == cn[c]) & (df.term == nm[j])].sort_values("dt")
        ax.plot(h.dt, h.pred1, color="#52514e", lw=1.4, label="predicted, O(Δt)")
        if not np.allclose(h.pred2, h.pred1):
            ax.plot(h.dt, h.pred2, color="#52514e", lw=1.0, ls=(0, (4, 3)),
                    label="predicted, O(Δt²)")
        ax.errorbar(h.dt, h.pooled, yerr=2 * h.pooled_se, fmt="D", mfc="none", color="#0b0b0b",
                    ms=4, lw=0.8, label="full LS, all trajectories pooled ± 2 SE")
        ax.plot(h.dt, h.traj_mean, "^", mfc="none", color="#8a8984", ms=4,
                label="full LS, mean of single-trajectory fits")
        m = h.pastis_freq >= 0.2
        ax.plot(h.dt[m], h.pastis_mean_sel[m], "o", color="#2a78d6", ms=3.5,
                label="PASTIS, mean when selected (≥20%)")
        if "rob_freq" in h:
            m = h.rob_freq >= 0.2
            ax.plot(h.dt[m], h.rob_mean_sel[m], "s", color="#1baf7a", ms=3.5,
                    label="robust PASTIS, mean when selected (≥20%)")
        if "cv_freq" in h:
            m = h.cv_freq >= 0.2
            ax.plot(h.dt[m], h.cv_mean_sel[m], "x", color="#eb6834", ms=4,
                    label="CV, mean when selected (≥20%)")
        ax.axhline(0, color="#a3a29d", lw=0.6)
        ax.set(xscale="log", title=f"{cn[c]}: {nm[j]}", xlabel=r"$\Delta t$")
    h, l = axs.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7)
    fig.suptitle(f"{system}: FD1 {'diffusion' if target == 'diff' else 'drift'} — extra terms, "
                 f"predicted bias vs fitted coefficient", x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
