"""Point 4, exact version in the linear steady channel (kinlib/channel_harmonic.py, omega = 0, k = pi): wall data
u_w = cos(th), T_w = sin(th) at x = 0, wall x = 1 at rest.  The references are exact (no grid error), so the error
ratios NSF / cal are resolved for every mix.  Max abs error of u_y and T on x in [0.25, 0.75].
Usage: python3 mix_linear.py  ->  mix_linear.txt"""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from channel_harmonic import bgk, macro, coeffs
a, b, K, zs = coeffs(); k = np.pi; xs = list(np.linspace(0.25, 0.75, 11)); log = []
def p(s): print(s, flush=True); log.append(s)
MODELS = (('cal', 'cal', 'dnun'), ('NSF', 'nsf', 'dnun'), ('NSF-data', 'nsf', 'data'))
for eps in (0.01, 0.005, 0.0025):
    E = {}
    for cs, kw in (('U', dict(uw=(1, 0))), ('T', dict(Tw=(1, 0)))):
        kin = bgk(eps, k, 0.0, 1.0, xs=xs, **kw)
        for lab, mod, sm in MODELS:
            o, _ = macro(eps, k, 0.0, mod, a, b, K, zs, xs=xs, smode=sm, **kw)
            E[cs, lab] = {q: np.array([o[x][q] - kin[x][q] for x in xs]) for q in ('uy', 'T')}
    p(f'eps {eps}:  theta | u_y: cal NSF NSF-d | T: cal NSF NSF-d | T ratio NSF/cal, NSF-d/cal')
    for th in range(0, 180, 15):
        c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
        e = {(lab, q): np.abs(c * E['U', lab][q] + s * E['T', lab][q]).max() for lab, _, _ in MODELS for q in ('uy', 'T')}
        p(f'   {th:4d} | ' + ' '.join(f'{e[l, "uy"]:.1e}' for l, _, _ in MODELS) + ' | ' + ' '.join(f'{e[l, "T"]:.1e}' for l, _, _ in MODELS)
          + f' | {e["NSF", "T"] / e["cal", "T"]:5.2f} {e["NSF-data", "T"] / e["cal", "T"]:5.2f}')
open('mix_linear.txt', 'w').write('\n'.join(log) + '\n')
