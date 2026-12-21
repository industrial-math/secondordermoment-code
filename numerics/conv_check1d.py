"""Convergence of the BGK and relaxation solutions of the 1D periodic test at eps = 0.05, A = 1 (time step, velocity grid).
Writes conv_check1d.json."""
import numpy as np, json
from nl1d import run_bgk, run_relax, init_shear
eps = 0.05; h = eps**2 / 4; Q = ('uy', 'T')
d = lambda a, b: float(max(np.abs(a[q] - b[q]).max() for q in Q))
b0 = run_bgk(eps, init_shear, 0.05, h, Nx=32, nv=24)
out = dict(bgk_time=d(b0, run_bgk(eps, init_shear, 0.05, h / 2, Nx=32, nv=24)),
           bgk_velocity=d(b0, run_bgk(eps, init_shear, 0.05, h, Nx=32, nv=32)))
r0 = run_relax(eps, init_shear, 0.05, h, Nx=32, alg=True)
out['relax_time'] = d(r0, run_relax(eps, init_shear, 0.05, h / 2, Nx=32, alg=True))
print(out); json.dump(out, open('conv_check1d.json', 'w'))
