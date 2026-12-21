import numpy as np, json, time
from relax2d_wall import run, at
from wall2d_case import WALLS
from kin2d_run import XS
for eps in (0.05, 0.02, 0.01, 0.005):
    R = {}
    for N in (64, 128):
        r = run(eps, WALLS, N=N, Ny=12, tend=4.0, model='old', data='nl'); R[N] = {q: at(r, q, XS) for q in ('ux', 'uy', 'T', 'rho')}
    d = json.load(open(f'wall2d_relax_{eps}.json'))
    d['oldnl'] = {q: ((4 * R[128][q] - R[64][q]) / 3).tolist() for q in R[64]}
    d['oldnl_h'] = {q: float(np.abs(R[128][q] - R[64][q]).max() / 3) for q in R[64]}
    json.dump(d, open(f'wall2d_relax_{eps}.json', 'w')); print(eps, 'done', flush=True)
