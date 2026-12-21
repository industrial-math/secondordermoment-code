"""Reference accuracy of the Couette BGK solutions: third grid and velocity-grid refinement (cases I, II).
Writes couette_refcheck.json: per case/eps the change of the extrapolated reference when the finest pair of grids is used,
the change of a single-grid solution under velocity refinement, and the calibrated error against the refined reference."""
import numpy as np, json, sys, time
from scipy.interpolate import interp1d
from nlwall import BGKCouette, relax_couette, D
xs = np.linspace(0.25, 0.75, 11); Q = ('uy', 'T', 'rho')
cases = {'I': ((-1., 1.), (-1., 1.)), 'II': ((-1., 1.), (0., 2.))}
zu, zT = 1.437112, 1.955718; al, be = 1 / zu, (D + 2) / zT
out = {}
for c in sys.argv[1:] or ['I', 'II']:
    uw, Tw = cases[c]; out[c] = {}
    for eps in (0.02, 0.01, 0.005):
        t = time.time(); G = {}
        for g in ((1.2, 0.008), (1.1, 0.004), (1.05, 0.002)):
            k = BGKCouette(eps, uw, Tw, grid=g).solve(maxit=6)
            G[g] = {q: interp1d(k['x'], k[q], kind='cubic')(xs) for q in Q}
        kv = BGKCouette(eps, uw, Tw, grid=(1.1, 0.004), nh=24, ny=16).solve(maxit=6)
        V = {q: interp1d(kv['x'], kv[q], kind='cubic')(xs) for q in Q}
        g0, g1, g2 = G[(1.2, 0.008)], G[(1.1, 0.004)], G[(1.05, 0.002)]
        r01 = {q: (4 * g1[q] - g0[q]) / 3 for q in Q}; r12 = {q: (4 * g2[q] - g1[q]) / 3 for q in Q}
        rel = relax_couette(eps, uw, Tw, al, be, xs=xs, model='alg', data='full')
        d = dict(third_grid={q: float(np.abs(r12[q] - r01[q]).max()) for q in Q},
                 velocity={q: float(np.abs(V[q] - g1[q]).max()) for q in Q},
                 err_cal_ref01={q: float(np.abs(rel[q] - r01[q]).max()) for q in Q},
                 err_cal_ref12={q: float(np.abs(rel[q] - r12[q]).max()) for q in Q})
        out[c][str(eps)] = d
        print(c, eps, f'{time.time()-t:.0f}s', {k: {q: f'{v:.1e}' for q, v in dd.items()} for k, dd in d.items()}, flush=True)
        json.dump(out, open('couette_refcheck.json', 'w'), indent=1)
