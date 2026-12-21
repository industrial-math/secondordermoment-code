"""Point 2 of the NSF comparison: wall data that change on the kinetic time scale.  Linear time-harmonic channel
(kinlib/channel_harmonic.py), wavenumber k = pi along the wall, wall at x = 0 oscillating with frequency omega in
(A) tangential velocity u_w = e^{i omega t} (oscillating plate, Stokes' second problem with a y-modulation) or
(B) temperature T_w = e^{i omega t}.  In the scaled variables the kinetic (collision) time is eps^2, so
omega eps^2 = O(1) is the regime of fast wall data; the Stokes layer then is a few mean free paths thick.
Measured against linearized BGK: wall shear stress Th_xy(0) in (A) and wall heat flux Gam_x(0) in (B) (relative
error, complex amplitude), and the maximal absolute error of u_y (A) or T (B) for x >= 5 eps (data amplitude 1).
Usage: python3 unsteady_wall.py  ->  unsteady_wall.txt"""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from channel_harmonic import bgk, macro, coeffs
a, b, K, zs = coeffs(); k = np.pi; log = []
def p(s): print(s, flush=True); log.append(s)
MODELS = (('cal', 'cal', 'dnun'), ('NSF', 'nsf', 'dnun'), ('NSF-data', 'nsf', 'data'))
for case, kw, fl, fq in (('A: oscillating wall velocity', dict(uw=(1, 0)), 'b', 'uy'), ('B: oscillating wall temperature', dict(Tw=(1, 0)), 'gx', 'T')):
    p(f'{case}; wall flux {"Th_xy" if fl == "b" else "Gam_x"}(0) relative error | max abs error of {fq} for x >= 5 eps')
    p('   eps    omega eps^2 | |BGK flux| | ' + ' | '.join(f'{m[0]:>8s} flux, field' for m in MODELS))
    for eps in (0.01, 0.005):
        xs = [0.0] + list(np.linspace(0, 0.5, 201)[1:])
        for c in (0.0, 2 * np.pi * eps**2, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            om = c / eps**2; kin = bgk(eps, k, om, 1.0, xs=xs, **kw)
            line = f'  {eps:6.3f} {c:10.4f}  | {abs(kin[0.0][fl]):.2e} |'
            for lab, mod, sm in MODELS:
                o, res = macro(eps, k, om, mod, a, b, K, zs, xs=xs, smode=sm, **kw)
                ef = abs(o[0.0][fl] - kin[0.0][fl]) / abs(kin[0.0][fl])
                eu = max(abs(o[x][fq] - kin[x][fq]) for x in xs if x >= 5 * eps)
                line += f'  {ef:8.1e}  {eu:8.1e}   |'
            p(line)
# velocity resolution of BGK at the fastest frequencies
for c in (1.0, 3.0):
    eps = 0.01; om = c / eps**2
    for kw, fl in ((dict(uw=(1, 0)), 'b'), (dict(Tw=(1, 0)), 'gx')):
        k1 = bgk(eps, k, om, 1.0, xs=[0.0], **kw)[0.0][fl]; k2 = bgk(eps, k, om, 1.0, xs=[0.0], nh=24, ny=28, **kw)[0.0][fl]
        p(f'BGK velocity grid check, eps {eps}, omega eps^2 {c}, {fl}(0): relative change (16x20 -> 24x28 nodes) {abs(k2 - k1) / abs(k2):.1e}')
open('unsteady_wall.txt', 'w').write('\n'.join(log) + '\n')
