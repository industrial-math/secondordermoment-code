import numpy as np, sys
from relax2d_wall import run
from wall2d_case import WALLS
from kin2d_run import kinetic
eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
rr = run(eps, WALLS, N=64, Ny=12, tend=3.0)
ref = kinetic(eps, WALLS, rr); print('base n', ref['n'], 'res', ref['res'], f"{ref['time']:.0f}s", flush=True)
for lab, kw in (('grid (1.1,0.005)', dict(grid=(1.1, 0.005))), ('Ny 16', dict(Ny=16)), ('nh 16', dict(nh=16)), ('ny 16', dict(ny=16))):
    o = kinetic(eps, WALLS, rr, **kw)
    print(lab, ' '.join(f"{q}: {np.abs(o[q]-ref[q]).max():.1e}" for q in ('ux', 'uy', 'T', 'rho')), f"res {o['res']:.0e} {o['time']:.0f}s", flush=True)
