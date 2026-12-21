"""Archived checks quoted in the paper: (a) cubic-term effect with Galilean-boosted data, (b) 2D periodic resolution,
(c) validation of the 2D kinetic wall solver against the linearized BGK mode solver."""
import numpy as np, json, sys
what = sys.argv[1]
if what == 'cubic':
    from nl1d import run_relax, init_shear, D
    U = 1.0; res = {}
    for eps in (0.025, 0.0125, 0.00625):
        def init(x, eps=eps):
            r, u, T = init_shear(x); u = u.copy(); u[0] = u[0] + U * (1 + eps * r); T = T + eps * U**2 * (1 + eps * r) / D
            return r, u, T
        a = run_relax(eps, init, 0.05, eps**2 / 4, Nx=32, alg=True); b = run_relax(eps, init, 0.05, eps**2 / 4, Nx=32, alg=True, cubic=False)
        res[eps] = {q: float(np.abs(a[q] - b[q]).max()) for q in ('uy', 'T', 'rho')}
        print(eps, res[eps], 'T/eps', res[eps]['T'] / eps, flush=True)
    json.dump({str(k): v for k, v in res.items()}, open('check_cubic.json', 'w'))
elif what == 'res2d':
    from nl2d import run_bgk2, init_tg
    eps = 0.05; h = eps**2 / 4
    a = run_bgk2(eps, init_tg(1.0), 0.05, h, N=16, nv=20); b = run_bgk2(eps, init_tg(1.0), 0.05, h, N=16, nv=24)
    c = run_bgk2(eps, init_tg(1.0), 0.05, h, N=32, nv=20)
    out = {'nv20_vs_24': max(float(np.abs(a[q] - b[q]).max()) for q in ('ux', 'uy', 'T')),
           'N16_vs_32': max(float(np.abs(a[q] - c[q][::2, ::2]).max()) for q in ('ux', 'uy', 'T'))}
    print(out); json.dump(out, open('check_res2d.json', 'w'))
elif what == 'modesolver':
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
    from channel_unsteady import bgk_channel_t
    from nlwall2d import BGK2D, build_J0, solve_nk3
    from scipy.interpolate import interp1d
    A = 1e-3; k = 2 * np.pi; eps = 0.05; Ny = 8; xs = list(np.linspace(0.25, 0.75, 11)); y = np.arange(Ny) / Ny; out = {}
    for case in ('A', 'B'):
        if case == 'A': walls = dict(uw0=lambda y: A * np.cos(k * y), Tw0=lambda y: 0 * y, uw1=lambda y: 0 * y, Tw1=lambda y: 0 * y); kw = dict(uw=(A, 0))
        else: walls = dict(uw0=lambda y: 0 * y, Tw0=lambda y: A * np.cos(k * y), uw1=lambda y: 0 * y, Tw1=lambda y: 0 * y); kw = dict(Tw=(A, 0))
        ex, _ = bgk_channel_t(eps, k, 0.0, 1.0, **kw, xs=xs, nh=16, ny=20)
        E = {q: np.real(np.array([ex[x][q] for x in xs])[:, None] * np.exp(1j * k * y)[None, :]) for q in ('uy', 'T')}
        for lev in (0, 1):
            grid = (1.2, 0.01, lev); B0, M, tb = build_J0(eps, grid, Ny, 12, 12, batch=8); B = BGK2D(eps, walls, grid=grid, Ny=Ny, nh=12, ny=12)
            r = solve_nk3(B, M, tb, np.zeros(B.nz()), maxit=5, verbose=False)
            o = {q: interp1d(r['x'], r[q], axis=0, kind='cubic')(xs) for q in ('uy', 'T')}
            out[f'{case}_L{lev}'] = {q: float(np.max(np.abs(o[q] - E[q])) / np.max(np.abs(E[q]))) for q in ('uy', 'T')}
            print(case, lev, out[f'{case}_L{lev}'], flush=True)
            if lev == 0: o0 = o
        oe = {q: (4 * o[q] - o0[q]) / 3 for q in o}
        out[f'{case}_extrap'] = {q: float(np.max(np.abs(oe[q] - E[q])) / np.max(np.abs(E[q]))) for q in ('uy', 'T')}
        print(case, 'extrap', out[f'{case}_extrap'], flush=True)
    json.dump(out, open('check_modesolver.json', 'w'))
