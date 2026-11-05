"""Lorenz bump x polynomial test functions.  Same setup as
weakform_lorenz_gridcheck.py: trajectory 459, levels 5 and 10 (dt = 0.001, 0.006), WTr with the
TRUE drift fed, true-support least squares, relative coefficient error per nonzero column, cond of
the column-normalised A.  Families: order 0 / 1 / 2 on the main 6^3 grid (same `keep`), order 1 on
12^3, strong form as reference.  Diagnosis only.
  python weakform_lorenz_shapecheck.py  ->  results/weakform/lorenz_shapecheck.md"""
import os, sys; os.environ["OPENBLAS_NUM_THREADS"]="1"; sys.path.insert(0,'src'); sys.path.insert(0,'.')
import numpy as np, weakform as wf
from systems import SYSTEMS; from pipeline_sums import _restrict_cfg
from truth import true_drift, true_diffusion; from run_weakform import get_grid
from make_tables_pastis import col_names
cfg=_restrict_cfg(SYSTEMS['lorenz'])
T={'drift':true_drift('lorenz',cfg.drift_E),'diff':true_diffusion('lorenz',cfg.diff_E,cfg.pairs)}
DN=col_names('lorenz','diff'); SHOW=['Σ11','Σ22','Σ31','Σ33']
g6=get_grid('lorenz','main')
wf.GRID_SPECS.setdefault('t12',{})['lorenz']=(12,(0.01,0.99),1.0)
g12=wf.make_grid('lorenz','t12')[0]
fams=[('order 0, 6^3',wf.PolyGrid(g6,0),'kernel'),('order 1, 6^3',wf.PolyGrid(g6,1),'kernel'),
      ('order 2, 6^3',wf.PolyGrid(g6,2),'kernel'),('order 1, 12^3',wf.PolyGrid(g12,1),'kernel'),
      ('strong (dictionary)',g6,'dict')]
for _,g,_w in fams[:3]: assert np.array_equal(g.keep,g6.keep)    # never re-pruned

def tsls(A,B,Tc):
    """true-support LS rel err per column (nan for all-zero true columns)."""
    out=[]
    for c in range(B.shape[1]):
        s=np.flatnonzero(Tc[:,c]); x=np.zeros(A.shape[1])
        x[s]=np.linalg.lstsq(A[:,s],B[:,c],rcond=None)[0]
        out.append(np.linalg.norm(x-Tc[:,c])/np.linalg.norm(Tc[:,c]))
    return out
def cond(A):
    sv=np.linalg.svd(A/np.linalg.norm(A,axis=0),compute_uv=False); return sv[0]/sv[-1]

md=["# Lorenz weak-form diffusion: bump x polynomial test functions (Nov 3)","",
    "Trajectory 459, WTr with the true drift fed, true-support least squares (diagnosis only; "
    "no selection). Rel err = ||c_hat - c|| / ||c|| per column. cond = condition number of the "
    "column-normalised diffusion A. Drift = WTr drift, max rel err over b1, b2, b3. "
    "Script: `weakform_lorenz_shapecheck.py`.",""]
res={}
for li,S in zip([5,10], wf.simulate_levels(cfg,459,levels=[5,10])):
    dt=float(cfg.dts[li])
    md+=[f"## dt = {dt:g}","","| family / grid | K | "+" | ".join(SHOW)+" | max drift rel err | cond (diff) |",
         "|---|---|"+"---|"*(len(SHOW)+2)]
    for name,g,w in fams:
        L=wf.LevelData(S,dt,cfg,g,weights=w)
        R=wf.rows_pass1(L); R.update(wf.rows_pass2(L,T['drift'],T['drift']))
        A,B=wf.systems_of(R,dt,'diff','WTr'); e=dict(zip(DN,tsls(A,B,T['diff'])))
        Ad,Bd=wf.systems_of(R,dt,'drift','WTr'); ed=max(tsls(Ad,Bd,T['drift']))
        res[(dt,name)]=(e,ed)
        line=f"| {name} | {A.shape[0]} | "+" | ".join(f"{e[k]:.3f}" for k in SHOW)+f" | {ed:.4f} | {cond(A):.1e} |"
        md.append(line); print(dt,line,flush=True)
    md.append("")
open('results/weakform/lorenz_shapecheck.md','w').write("\n".join(md)+"\n")
