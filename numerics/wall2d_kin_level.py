import numpy as np, json, sys
from relax2d_wall import run
from wall2d_case import WALLS
from kin2d_run import kinetic
eps = float(sys.argv[1]); lev = int(sys.argv[2])
rr = run(eps, WALLS, N=64, Ny=12, tend=4.0)
o = kinetic(eps, WALLS, rr, grid=(1.2, 0.01, lev), batch=6)
print(eps, 'level', lev, 'n', o['n'], f"{o['time']:.0f}s res {o['res']:.1e} lam {o['lam']:.1e}", flush=True)
json.dump({q: o[q].tolist() for q in ('ux', 'uy', 'T', 'rho')}, open(f'wall2d_kinL{lev}_{eps}.json', 'w'))
