"""2D periodic nonlinear test, d = 2: BGK (nu = rho_f) vs relaxation systems, Fourier in (x,y), ETDRK4."""
import numpy as np, sys, json, time
from nl1d import ETD, vgrid, maxw_ratio, D

def run_bgk2(eps, init, tend, h, N=16, nv=20):
    vx, vy, w = vgrid(nv); x = np.arange(N) / N
    X, Y = np.meshgrid(x, x, indexing='ij'); k = 2 * np.pi * np.fft.fftfreq(N, 1 / N)
    KX, KY = np.meshgrid(k, k, indexing='ij')
    rho, u, T = init(X, Y)
    g = maxw_ratio(eps, rho.ravel(), u.reshape(2, -1), T.ravel(), vx, vy).reshape(N, N, -1)
    L = -1j * (KX[..., None] * vx + KY[..., None] * vy) / eps - 1 / eps**2
    Phi = np.stack([np.ones_like(vx), vx, vy, vx**2 + vy**2], 1); G = Phi.T @ (Phi * w[:, None])
    def moments(g):
        r = g @ w; ux = g @ (w * vx); uy = g @ (w * vy); T = g @ (w * (vx**2 + vy**2)) / D - r
        return r, ux, uy, T
    def N_(gh):
        g = np.fft.ifft2(gh, axes=(0, 1)).real; r, ux, uy, T = moments(g)
        m = maxw_ratio(eps, r.ravel(), np.stack([ux.ravel(), uy.ravel()]), T.ravel(), vx, vy).reshape(g.shape)
        lam = np.linalg.solve(G, ((((g - m) * w) @ Phi)[..., None]))[..., 0]; m = m + lam @ Phi.T
        return np.fft.fft2(m / eps**2 + r[..., None] * (m - g) / eps, axes=(0, 1))
    et = ETD(L.reshape(-1, L.shape[-1]), h, True)
    gh = np.fft.fft2(g, axes=(0, 1)).reshape(N * N, -1); n = int(round(tend / h))
    Nf = lambda z: N_(z.reshape(N, N, -1)).reshape(N * N, -1)
    for _ in range(n): gh = et.step(gh, Nf)
    g = np.fft.ifft2(gh.reshape(N, N, -1), axes=(0, 1)).real; r, ux, uy, T = moments(g)
    return dict(rho=r, ux=ux, uy=uy, T=T)

def init_fluxes(eps, init, X, Y, nv=20):
    vx, vy, w = vgrid(nv); rho, u, T = init(X, Y)
    m = maxw_ratio(eps, rho.ravel(), u.reshape(2, -1), T.ravel(), vx, vy)
    A = ((vx**2 - vy**2) / 2, vx * vy); B = (vx * (vx**2 + vy**2 - 4) / 2, vy * (vx**2 + vy**2 - 4) / 2)
    sh = X.shape
    return [(m @ (w * A[0])).reshape(sh), (m @ (w * A[1])).reshape(sh), (2 * m @ (w * B[0])).reshape(sh), (2 * m @ (w * B[1])).reshape(sh)]

def run_relax2(eps, init, tend, h, N=16, coupling=True, rate=True, trate=True, cubic=True):
    """second-order system (algebraic form); coupling/rate/trate/cubic all False = DKKPTZ system."""
    x = np.arange(N) / N; X, Y = np.meshgrid(x, x, indexing='ij'); k = 2 * np.pi * np.fft.fftfreq(N, 1 / N)
    KX, KY = np.meshgrid(k, k, indexing='ij'); c = 0.25 if coupling else 0.0; kp = 2.0 if coupling else 0.0
    L = np.zeros((N * N, 8, 8), complex)
    for j, (kx, ky) in enumerate(zip(KX.ravel(), KY.ravel())):
        a, b = 1j * kx / eps, 1j * ky / eps; M = np.zeros((8, 8), complex)
        M[0, 1] = -a; M[0, 2] = -b
        M[1, 4] = -a; M[1, 5] = -b; M[1, 0] = -a; M[1, 3] = -a
        M[2, 5] = -a; M[2, 4] = b; M[2, 0] = -b; M[2, 3] = -b
        M[3, 1] = -a; M[3, 2] = -b; M[3, 6] = -a / 2; M[3, 7] = -b / 2
        M[4, 1] = -a; M[4, 2] = b; M[4, 6] = -c * a; M[4, 7] = c * b; M[4, 4] = -1 / eps**2
        M[5, 2] = -a; M[5, 1] = -b; M[5, 7] = -c * a; M[5, 6] = -c * b; M[5, 5] = -1 / eps**2
        M[6, 3] = -4 * a; M[6, 4] = -kp * a; M[6, 5] = -kp * b; M[6, 6] = -1 / eps**2
        M[7, 3] = -4 * b; M[7, 5] = -kp * a; M[7, 4] = kp * b; M[7, 7] = -1 / eps**2
        L[j] = M
    def N_(Uh):
        U = np.fft.ifft2(Uh.reshape(N, N, 8), axes=(0, 1)).real; rho, ux, uy, T, a, b, gx, gy = np.moveaxis(U, -1, 0)
        r = rho if rate else 0 * rho; tr = T if trate else 0 * T; q = ux**2 + uy**2; cub = eps**2 * q if cubic else 0 * q
        out = np.zeros_like(U)
        out[..., 4] = (eps * (ux**2 - uy**2) / 2 - eps * r * a) / eps**2
        out[..., 5] = (eps * ux * uy - eps * r * b) / eps**2
        out[..., 6] = (4 * eps * ux * T * (1 - 2 * eps * tr) - cub * ux - eps * (r - 2 * tr) * gx) / eps**2
        out[..., 7] = (4 * eps * uy * T * (1 - 2 * eps * tr) - cub * uy - eps * (r - 2 * tr) * gy) / eps**2
        return np.fft.fft2(out, axes=(0, 1)).reshape(N * N, 8)
    rho, u, T = init(X, Y); a, b, gx, gy = init_fluxes(eps, init, X, Y)
    U = np.stack([rho, u[0], u[1], T, a, b, gx, gy], -1)
    et = ETD(L, h, False); Uh = np.fft.fft2(U, axes=(0, 1)).reshape(N * N, 8); n = int(round(tend / h))
    for _ in range(n): Uh = et.step(Uh, N_)
    U = np.fft.ifft2(Uh.reshape(N, N, 8), axes=(0, 1)).real
    return dict(rho=U[..., 0], ux=U[..., 1], uy=U[..., 2], T=U[..., 3])

def init_tg(A):
    def init(X, Y):
        s = 2 * np.pi
        ux = A * np.sin(s * X) * np.cos(s * Y); uy = -A * np.cos(s * X) * np.sin(s * Y)
        T = A * (np.cos(s * X) + 0.5 * np.sin(s * (X + Y)))
        return -T, np.array([ux, uy]), T
    return init

MODELS = {'new': {}, 'old': dict(coupling=False, rate=False, trate=False, cubic=False),
          'no coupling': dict(coupling=False), 'no T-rate': dict(trate=False), 'no rho-rate': dict(rate=False)}

if __name__ == "__main__":
    A = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    epss = [float(e) for e in sys.argv[2:]] or [0.1, 0.05, 0.025, 0.0125]
    tend = 0.05; res = {}
    for eps in epss:
        h = eps**2 / 4; t0 = time.time(); out = {}
        for lab, a in (('full', A), ('lin', 1e-4)):
            kb = run_bgk2(eps, init_tg(a), tend, h)
            for name, kw in MODELS.items():
                r = run_relax2(eps, init_tg(a), tend, h, **kw)
                out[(lab, name)] = {q: (r[q] - kb[q]) / a * A for q in ('ux', 'uy', 'T')}
        line = {}
        for name in MODELS:
            tot = max(np.abs(out[('full', name)][q]).max() for q in ('ux', 'uy', 'T'))
            nl = max(np.abs(out[('full', name)][q] - out[('lin', name)][q]).max() for q in ('ux', 'uy', 'T'))
            line[name] = (float(tot), float(nl))
        res[eps] = line
        print(eps, '  '.join(f"{n}: tot {v[0]:.2e} nl {v[1]:.2e}" for n, v in line.items()), f"({time.time()-t0:.0f}s)", flush=True)
        json.dump({str(k): v for k, v in res.items()}, open(f'nl2d_A{A}.json', 'w'))
