from nl1d import *
import json, sys
amp = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
U = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0      # uniform background flow u_x = U
tend = 0.05; nv = 24 if amp <= 1 else 32; Nx = 32
models = {'new': {}, 'old': dict(coupling=False, rate=False, cubic=False, T2=False),
          'coupling only': dict(rate=False, cubic=False, T2=False),
          'no T2': dict(T2=False), 'no rate': dict(rate=False),
          'no cubic': dict(cubic=False), 'no coupling': dict(coupling=False),
          'new alg': dict(alg=True)}
def scaled(a, eps=0.0):
    """amplitude a; background flow: Galilean boost of the data by the physical velocity eps*a*U
    (momentum u_x = a U (1 + eps rho), energy T + eps (a U)^2 (1 + eps rho)/d)."""
    def init(x):
        r, u, T = init_shear(x); r, u, T = a * r, a * u, a * T
        u[0] = u[0] + a * U * (1 + eps * r); T = T + eps * (a * U)**2 * (1 + eps * r) / D
        return r, u, T
    return init
res = {}
for eps in ([0.1, 0.05, 0.025, 0.0125, 0.00625] if amp <= 1 else [0.05, 0.025, 0.0125, 0.00625, 0.003125]):
    h = eps**2 / 4
    out = {}
    for lab, A in (('full', amp), ('lin', 1e-4)):
        kb = run_bgk(eps, scaled(A, eps), tend, h, Nx=Nx, nv=nv)
        for name, kw in models.items():
            r = run_relax(eps, scaled(A, eps), tend, h, Nx=Nx, **kw)
            out[(lab, name)] = {q: (r[q] - kb[q]) / A * amp for q in ('rho', 'uy', 'T')}
    line = {}
    for name in models:
        tot = max(np.max(np.abs(out[('full', name)][q])) for q in ('uy', 'T'))
        nl = max(np.max(np.abs(out[('full', name)][q] - out[('lin', name)][q])) for q in ('uy', 'T'))
        line[name] = (tot, nl)
    res[eps] = line
    print(eps, '  '.join(f"{n}: tot {v[0]:.2e} nl {v[1]:.2e}" for n, v in line.items()), flush=True)
json.dump({str(k): v for k, v in res.items()}, open(f'study1d_amp{amp}' + (f'_U{U}' if U else '') + '_v2.json', 'w'))
