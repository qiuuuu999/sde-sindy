"""Bit-for-bit re-check: order-0 row of lorenz_shapecheck.md from the cached traj 459 (and that the
cached path equals a fresh simulate_levels([5, 10]))."""
from lfx import *
fresh = wf.simulate_levels(CFG, 459, levels=[5, 10])
for dt, S in zip((0.001, 0.006), fresh):
    assert np.array_equal(S, load(459, dt)), dt
    for name, g in (('PolyGrid order 0', wf.PolyGrid(box_grid(6), 0)), ('Grid', box_grid(6))):
        R = rows(S, dt, g)
        _, e = tsls(R['Aq'], R['Bq'], TQ)
        _, ed = tsls(R['Ad'], R['Bd'], TD)
        e = dict(zip(DN, e))
        print(dt, name, ' '.join(f'{e[k]:.3f}' for k in SHOW), f'{np.nanmax(ed):.4f}', f'{cond(R["Aq"]):.1e}', flush=True)
