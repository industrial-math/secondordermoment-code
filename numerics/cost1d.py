"""Point 1 of the NSF comparison (cost at equal accuracy), 1D periodic shear test of Section 7.1 (A = 1, d = 2):
both models with the same ETDRK4 scheme (stiff linear part exact per Fourier mode, Nx = 32), time step h varied.
For each model and output time, the error in (u_y, T) against BGK (h = eps^2/4, Nx = 32, nv = 24, as in
nsf_flux1d.py) and the wall-clock time; the cheapest run whose error is within 10% of the model error
(the error at the smallest h) gives the cost at the model's accuracy.
Usage: python3 cost1d.py  ->  cost1d.txt"""
import numpy as np, time
from nl1d import run_bgk, run_relax, init_shear
from nsf1d import run_nsf
log = []
def p(s): print(s, flush=True); log.append(s)
ini = init_shear
for eps in (0.025, 0.0125):
    for tlab, tend in (('t = 0.05', 0.05), ('t = eps^2', eps**2), ('t = 4 eps^2', 4 * eps**2)):
        kb = run_bgk(eps, ini, tend, eps**2 / 4, Nx=32, nv=24)
        p(f'eps {eps}  {tlab}:')
        for name in ('cal', 'NSF'):
            rows = []
            for fac in (4, 1, 1 / 4, 1 / 16, 1 / 64, 1 / 256):
                h = eps**2 * fac
                if h > tend: continue
                h = tend / max(1, int(round(tend / h)))
                t = time.time()
                r = run_nsf(eps, ini, tend, h, Nx=32) if name == 'NSF' else run_relax(eps, ini, tend, h, Nx=32, alg=True)
                dt_ = time.time() - t
                e = max(np.abs(r[q] - kb[q]).max() for q in ('uy', 'T'))
                rows.append((h, e, dt_, int(round(tend / h))))
            emod = rows[-1][1]
            ok = [r for r in rows if np.isfinite(r[1]) and r[1] <= 1.1 * emod]
            best = min(ok, key=lambda r: r[2])
            p(f'   {name:4s} model error {emod:.2e}; cheapest run within 10%: h = {best[0]:.2e} ({best[3]} steps), {best[2]:.2f} s;  all (h, err, s): '
              + ', '.join(f'({r[0]:.1e}, {r[1]:.1e}, {r[2]:.2f})' for r in rows))
open('cost1d.txt', 'w').write('\n'.join(log) + '\n')
