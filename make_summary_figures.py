"""Per-dt diffusion figures for the summary (each dt separately, not the average
over dt <= 0.01).  Existing CSVs only, nothing is rerun.  Trap / WTr, diffusion.
  python make_summary_figures.py  ->  figures/summary/diffusion_exact_per_dt.png,
                                      figures/summary/diffusion_err_per_dt.png"""
import csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'results', 'weakform')
OUT = os.path.join(ROOT, 'figures', 'summary')
SYSTEMS = [('double_well', 'Double well'), ('vdp', 'Van der Pol'), ('lorenz', 'Lorenz')]
# (label, file suffix, rule, method, variant); colours as figures/weakform_short/double_well_AB_simple.png
LINES = [('strong, no weighting', 'strong_rates', 'PASTIS', 'Trap', None),
         ('strong, weighted', 'strong_rates', 'PASTIS_rob', 'Trap', None),
         ('weak, no weighting', 'rates', 'PASTIS_h', 'WTr', 'main'),
         ('weak, weighted', 'rates', 'PASTIS_w', 'WTr', 'main')]
COLORS = ['#c9c9c9', '#7f7f7f', '#9ecae1', '#2171b5']


def series(system, suffix, rule, meth, variant):
    rows = [r for r in csv.DictReader(open(os.path.join(RES, f'{system}_{suffix}.csv')))
            if r['target'] == 'diff' and r['method'] == meth and r['rule'] == rule
            and (variant is None or r['variant'] == variant)]
    rows.sort(key=lambda r: float(r['dt']))
    return ([float(r['dt']) for r in rows], [float(r['exact']) for r in rows],
            [float(r['err_med']) for r in rows], {int(r['n']) for r in rows})


def figure(col, ylabel, fname, logy):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=150)
    for ax, (s, title) in zip(axes, SYSTEMS):
        ns = {}
        for (lab, *spec), c in zip(LINES, COLORS):
            dt, ex, er, n = series(s, *spec)
            ns[lab] = n
            ax.plot(dt, ex if col == 'exact' else er, 'o-', color=c, label=lab, ms=4, lw=1.8)
        ax.axvline(0.01, color='k', ls=':', lw=1)
        ax.set_xscale('log')
        if logy:
            ax.set_yscale('log')
        else:
            ax.set_ylim(-3, 103)
        if s == 'lorenz':
            nw, nst = ns['weak, weighted'].pop(), ns['strong, weighted'].pop()
            # short title so the panel is not cut off (Nov 3 summary)
            title += (f' ({nw} resamples, weak and strong)' if nw == nst
                      else f' (weak: {nw}, strong: {nst} resamples)')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('dt')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Diffusion, Trap / WTr', fontsize=12)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


figure('exact', '% of resamples with exactly the true terms', 'diffusion_exact_per_dt.png', False)
figure('err', 'median coefficient error', 'diffusion_err_per_dt.png', True)
