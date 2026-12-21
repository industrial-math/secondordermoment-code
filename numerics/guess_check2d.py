"""Solver-floor check: eps=0.005 level-0 kinetic solve from different initial guesses / more Newton steps."""
import numpy as np, json
from relax2d_wall import run
from wall2d_case import WALLS
from kin2d_run import kinetic
eps = 0.005
base = {q: np.array(v) for q, v in json.load(open('wall2d_kinL0_0.005.json')).items()}
out = {}
for name, kw, mi in (('uncal', dict(data='unc', alpha=np.sqrt(2/np.pi), beta=3*np.sqrt(2/np.pi)), 6), ('old', dict(model='old'), 6), ('cal_more', {}, 10)):
    try:
        rr = run(eps, WALLS, N=64, Ny=12, tend=4.0, **kw)
    except Exception as ex:
        print(name, 'skip', ex); continue
    o = kinetic(eps, WALLS, rr, grid=(1.2, 0.01, 0), batch=16, maxit=mi)
    d = {q: float(np.abs(o[q] - base[q]).max()) for q in base}
    out[name] = dict(diff=d, res=float(o['res']))
    print(name, 'res %.1e' % o['res'], ' '.join(f'{q}:{d[q]:.1e}' for q in d), flush=True)
json.dump(out, open('check_guess2d.json', 'w'), indent=1)
