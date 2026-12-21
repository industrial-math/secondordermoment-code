"""NSF baseline in the nonlinear periodic test (Section 7.1, Table 7.1 / 7.2 setup): nonlinear part of the
error (amplitude A minus scaled A = 1e-4) and total error, for NSF, (eq:model) (algebraic form) and (eq:old).
Usage: python3 nsf_study1d.py amp  -> nsf_study1d_amp{amp}.json"""
import numpy as np, json, sys
from nl1d import run_bgk, run_relax, init_shear
from nsf1d import run_nsf
amp = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
tend = 0.05; nv = 24 if amp <= 1 else 32; Nx = 32
def scaled(a):
    def init(x):
        r, u, T = init_shear(x); return a * r, a * u, a * T
    return init
models = {'nsf': None, 'new alg': dict(alg=True), 'old': dict(coupling=False, rate=False, cubic=False, T2=False)}
res = {}
epss = [0.1, 0.05, 0.025, 0.0125, 0.00625] if amp <= 1 else [0.05, 0.025, 0.0125, 0.00625, 0.003125]
for eps in epss:
    h = eps**2 / 4; out = {}
    for lab, A in (('full', amp), ('lin', 1e-4)):
        kb = run_bgk(eps, scaled(A), tend, h, Nx=Nx, nv=nv)
        for name, kw in models.items():
            r = run_nsf(eps, scaled(A), tend, h, Nx=Nx) if kw is None else run_relax(eps, scaled(A), tend, h, Nx=Nx, **kw)
            out[(lab, name)] = {q: (r[q] - kb[q]) / A * amp for q in ('uy', 'T')}
    line = {}
    for name in models:
        tot = max(np.max(np.abs(out[('full', name)][q])) for q in ('uy', 'T'))
        nl = max(np.max(np.abs(out[('full', name)][q] - out[('lin', name)][q])) for q in ('uy', 'T'))
        line[name] = (tot, nl)
    res[eps] = line
    print(eps, '  '.join(f"{n}: tot {v[0]:.2e} nl {v[1]:.2e}" for n, v in line.items()), flush=True)
    json.dump({str(k): v for k, v in res.items()}, open(f'nsf_study1d_amp{amp}.json', 'w'))
