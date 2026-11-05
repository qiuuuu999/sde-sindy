"""Oct 26: is Lorenz diffusion identifiable from weak rows? True-support LS of WTr diffusion (true drift
fed) on trajectory 459 at dt = 0.001 and 0.006, with the main 6^3 grid, 12^3 and 18^3 grids (same
quantile range, width = spacing) and the strong form (instrument = dictionary).  Diagnosis only.
  python weakform_lorenz_gridcheck.py  ->  printed; saved as results/weakform/lorenz_gridcheck.txt"""
import os, sys; os.environ["OPENBLAS_NUM_THREADS"]="1"; sys.path.insert(0,'src'); sys.path.insert(0,'.')
import numpy as np, weakform as wf
from systems import SYSTEMS; from pipeline_sums import _restrict_cfg
from truth import true_drift, true_diffusion; from run_weakform import get_grid
cfg=_restrict_cfg(SYSTEMS['lorenz'])
T={'drift':true_drift('lorenz',cfg.drift_E),'diff':true_diffusion('lorenz',cfg.diff_E,cfg.pairs)}
grids={'main 6^3':get_grid('lorenz','main')}
for n in (12,18):
    wf.GRID_SPECS.setdefault('t%d'%n,{})['lorenz']=(n,(0.01,0.99),1.0)
    grids[f'{n}^3']=wf.make_grid('lorenz','t%d'%n)[0]
for li,S in zip([5,10], wf.simulate_levels(cfg,459,levels=[5,10])):
    dt=float(cfg.dts[li])
    for name,g in list(grids.items())+[('strong (dictionary)',grids['main 6^3'])]:
        L=wf.LevelData(S,dt,cfg,g,weights='dict' if name.startswith('strong') else 'kernel')
        R=wf.rows_pass1(L); R.update(wf.rows_pass2(L,T['drift'],T['drift']))
        A,B=wf.systems_of(R,dt,'diff','WTr')
        errs=[];att=[]
        for c in range(B.shape[1]):
            s=np.flatnonzero(T['diff'][:,c]); x=np.zeros(A.shape[1])
            x[s]=np.linalg.lstsq(A[:,s],B[:,c],rcond=None)[0]
            errs.append(np.linalg.norm(x-T['diff'][:,c])/np.linalg.norm(T['diff'][:,c]))
        sv=np.linalg.svd(A/np.linalg.norm(A,axis=0),compute_uv=False)
        print(f"dt={dt} {name:20s} K={A.shape[0]:5d}  true-support LS rel err per col: "+" ".join(f'{e:.3f}' for e in errs)+f"   cond(col-normalised A)={sv[0]/sv[-1]:.1e}",flush=True)
