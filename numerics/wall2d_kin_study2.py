"""2D channel kinetic reference with nested grids (midpoint refinement levels 0,1[,2]) and the bordered Newton solver."""
import numpy as np, json, sys, time
from relax2d_wall import run
from wall2d_case import WALLS
from kin2d_run import kinetic
eps = float(sys.argv[1]); levels = int(sys.argv[2])
rr = run(eps, WALLS, N=64, Ny=12, tend=4.0)
G = []
for lev in range(levels):
    o = kinetic(eps, WALLS, rr, grid=(1.2, 0.01, lev), batch=32 if lev < 2 else 8)
    print(eps, 'level', lev, 'n', o['n'], f"{o['time']:.0f}s res {o['res']:.1e} lam {o['lam']:.1e}", flush=True)
    G.append({q: o[q] for q in ('ux', 'uy', 'T', 'rho')})
    json.dump({q: G[-1][q].tolist() for q in G[-1]}, open(f'wall2d_kinL{lev}_{eps}.json', 'w'))
