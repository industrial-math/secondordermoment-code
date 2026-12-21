"""Ablation of the nonlinear periodic test (A = 1) for the algebraic form (3.2) of the second-order system.
Same set-up as study1d.py; every incomplete version is built from the algebraic form. 'no T2' drops the
temperature dependence -2 eps T of the heat-flux rate and the factor (1 - 2 eps T) of its source.
Output: study1d_amp1.0_alg.json, {eps: {model: [total error, nonlinear part]}} (max over u_y and T, t = 0.05)."""
from nl1d import *
import json, sys
amp = 1.0; tend = 0.05; nv = 24; Nx = 32
models = {'new alg': dict(alg=True), 'old': dict(coupling=False, rate=False, cubic=False, T2=False),
          'coupling only': dict(rate=False, cubic=False, T2=False),
          'no T2': dict(alg=True, T2=False), 'no rate': dict(alg=True, rate=False),
          'no cubic': dict(alg=True, cubic=False), 'no coupling': dict(alg=True, coupling=False)}
epss = [float(e) for e in sys.argv[1:]] or [0.1, 0.05, 0.025, 0.0125, 0.00625]
def scaled(a):
    def init(x):
        r, u, T = init_shear(x); return a * r, a * u, a * T
    return init
res = {}
for eps in epss:
    h = eps**2 / 4; out = {}
    for lab, A in (('full', amp), ('lin', 1e-4)):
        kb = run_bgk(eps, scaled(A), tend, h, Nx=Nx, nv=nv)
        for name, kw in models.items():
            r = run_relax(eps, scaled(A), tend, h, Nx=Nx, **kw)
            out[(lab, name)] = {q: (r[q] - kb[q]) / A * amp for q in ('uy', 'T')}
    line = {}
    for name in models:
        tot = max(np.max(np.abs(out[('full', name)][q])) for q in ('uy', 'T'))
        nl = max(np.max(np.abs(out[('full', name)][q] - out[('lin', name)][q])) for q in ('uy', 'T'))
        line[name] = (tot, nl)
    res[eps] = line
    print(eps, '  '.join(f"{n}: nl {v[1]:.2e}" for n, v in line.items()), flush=True)
json.dump({str(k): v for k, v in res.items()}, open('study1d_amp1.0_alg.json', 'w'))
