"""M3: velocity-grid convergence of the nonlinear part of the error (1D periodic test, A=1) for (3.2) and (2.6)."""
import numpy as np, json
from nl1d import run_bgk, run_relax, init_shear
def scaled(a):
    def init(x):
        r, u, T = init_shear(x); return a * r, a * u, a * T
    return init
out = {}
for eps in (0.025, 0.0125, 0.00625):
    h = eps**2 / 4; out[eps] = {}
    for nv in (24, 32):
        e = {}
        for lab, A in (('full', 1.0), ('lin', 1e-4)):
            kb = run_bgk(eps, scaled(A), 0.05, h, Nx=32, nv=nv)
            for name, kw in (('alg', dict(alg=True)), ('old', dict(coupling=False, rate=False, cubic=False, T2=False))):
                r = run_relax(eps, scaled(A), 0.05, h, Nx=32, **kw)
                e[(lab, name)] = {q: (r[q] - kb[q]) / A for q in ('uy', 'T')}
        out[eps][nv] = {name: float(max(np.abs(e[('full', name)][q] - e[('lin', name)][q]).max() for q in ('uy', 'T'))) for name in ('alg', 'old')}
    print(eps, out[eps], flush=True)
json.dump({str(k): {str(n): v for n, v in d.items()} for k, d in out.items()}, open('nv_check1d.json', 'w'))
