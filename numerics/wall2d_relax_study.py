import numpy as np, json, sys, time
from relax2d_wall import run, at
from wall2d_case import WALLS
from kin2d_run import XS
aG = np.sqrt(2 / np.pi); bG = 3 * aG
VAR = {'full': dict(model='new', data='full'), 'lin': dict(model='new', data='lin'),
       'old': dict(model='old'), 'unc': dict(model='new', data='unc', alpha=aG, beta=bG)}
epss = [float(e) for e in sys.argv[1:]] or [0.05, 0.02, 0.01, 0.005]
for eps in epss:
    out = {}
    for name, kw in VAR.items():
        R = {}
        for N in (64, 128):
            t = time.time(); r = run(eps, WALLS, N=N, Ny=12, tend=4.0, **kw)
            R[N] = {q: at(r, q, XS) for q in ('ux', 'uy', 'T', 'rho')}
            print(eps, name, N, f'{time.time()-t:.0f}s change {r["change"]:.1e}', flush=True)
        out[name] = {q: ((4 * R[128][q] - R[64][q]) / 3).tolist() for q in R[64]}
        out[name + '_h'] = {q: float(np.abs(R[128][q] - R[64][q]).max() / 3) for q in R[64]}
    json.dump(out, open(f'wall2d_relax_{eps}.json', 'w'))
