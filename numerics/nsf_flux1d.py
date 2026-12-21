"""Where can (eq:model) be more accurate than NSF?  Periodic shear test of Section 7.1 (d = 2, amplitude A):
(i) errors of the fluxes Theta_xx, Theta_xy, Gamma_x, Gamma_y at t = 0.05, relative to max |flux| of BGK;
(ii) errors of u_y, T and of the fluxes at short times t = c eps^2 (initial layer; data not prepared).
Usage: python3 nsf_flux1d.py A  -> nsf_flux1d_A{A}.json"""
import numpy as np, json, sys
from nl1d import run_bgk, run_relax, init_shear
from nsf1d import run_nsf
A = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
def ini(x):
    r, u, T = init_shear(x); return A * r, A * u, A * T
models = {'nsf': None, 'new alg': dict(alg=True), 'old': dict(coupling=False, rate=False, cubic=False, T2=False)}
FL = ('a', 'b', 'gx', 'gy'); res = {}
for eps in (0.1, 0.05, 0.025, 0.0125, 0.00625):
    h = eps**2 / 4; res[eps] = {}
    for tlab, tend in (('t=0.05', 0.05), ('t=eps^2', eps**2), ('t=4eps^2', 4 * eps**2)):
        kb = run_bgk(eps, ini, tend, h, Nx=32, nv=24); line = {}
        for name, kw in models.items():
            r = run_nsf(eps, ini, tend, h, Nx=32) if kw is None else run_relax(eps, ini, tend, h, Nx=32, **kw)
            ef = {q: float(np.abs(r[q] - kb[q]).max() / np.abs(kb[q]).max()) for q in FL}
            ev = {q: float(np.abs(r[q] - kb[q]).max()) for q in ('uy', 'T')}
            line[name] = dict(fields=ev, fluxes_rel=ef)
        res[eps][tlab] = line
        print(eps, tlab, ' | '.join(f"{n}: u,T " + ' '.join(f"{v:.1e}" for v in d['fields'].values())
              + ' ; flux rel ' + ' '.join(f"{v:.1e}" for v in d['fluxes_rel'].values()) for n, d in line.items()), flush=True)
    json.dump({str(k): v for k, v in res.items()}, open(f'nsf_flux1d_A{A}.json', 'w'), indent=1)
