"""Steady nonlinear relaxation systems (d = 2) in the channel 0<x<1, periodic in y, by marching the AP IMEX scheme
(Section 7.4 of paper 2, 'Relaxation solver') to steady state. Staggered in x (centers: rho, T, u_y, a=Th_xx, g_y; faces: u_x, b=Th_xy, g_x),
pseudo-spectral in y. The steady state of the scheme satisfies the discrete steady equations independently of dt.
model='new': second-order system (algebraic form), Grad-form wall conditions with data
    data='full' (calibrated, nonlinear), 'lin' (calibrated, linear data), 'unc' (c=u_w, c_T=T_w; give alpha_G, beta_G)
model='old': system of DKKPTZ with slip/jump conditions incl. creep and strain jump (calibrated).
"""
import numpy as np, scipy.linalg as sla, time
D = 2

def run(eps, walls, N=64, Ny=12, model='new', data='full', alpha=1/1.437112, beta=4/1.955718,
        K=0.766323, zs=0.844585, tend=3.0, cfl=0.25, tol=1e-11, U0=None, verbose=False):
    e = eps; h = 1.0 / N; dt = cfl * h * h; q = dt / e
    new = model == 'new'; cc = 0.25 if new else 0.0; kp = 2.0 if new else 0.0
    xc = (np.arange(N) + 0.5) * h; y = np.arange(Ny) / Ny; ky = 2 * np.pi * np.fft.fftfreq(Ny, 1 / Ny)
    Dy = lambda f: np.fft.ifft(1j * ky * np.fft.fft(f, axis=-1), axis=-1).real
    W = {k: f(y) for k, f in walls.items()}
    dTw = [Dy(W['Tw0']), Dy(W['Tw1'])]; duw = [Dy(W['uw0']), Dy(W['uw1'])]
    uw = [W['uw0'], W['uw1']]; Tw = [W['Tw0'], W['Tw1']]
    # fields
    if U0 is None:
        rho = np.zeros((N, Ny)); T = np.zeros((N, Ny)); uy = np.zeros((N, Ny)); a = np.zeros((N, Ny)); gy = np.zeros((N, Ny))
        ux = np.zeros((N + 1, Ny)); b = np.zeros((N + 1, Ny)); gx = np.zeros((N + 1, Ny))
    else:
        rho, T, uy, a, gy, ux, b, gx = [f.copy() for f in U0]
    # Helmholtz (I - 2 q^2 (Dxx + Dyy)) p = rhs, Neumann in x, per y-mode
    Lx = (np.diag(-2 * np.ones(N)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)) / h**2
    Lx[0, 0] = Lx[-1, -1] = -1 / h**2
    LU = [sla.lu_factor(np.eye(N) - 2 * q**2 * (Lx - kk**2 * np.eye(N))) for kk in ky]
    ia = 0 if alpha == np.inf else 1 / alpha; ib = 0 if beta == np.inf else 1 / beta
    av = lambda f: 0.5 * (f[1:] + f[:-1])                      # faces -> centers / centers -> interior faces
    nsteps = int(np.ceil(tend / dt)); t0 = time.time()
    for n in range(nsteps):
        uxc = av(ux)
        r_a = (1 + e * rho) if new else 1.0
        if new:
            rG = 1 + e * rho - 2 * e * T; fT = 1 - 2 * e * T; q2 = uxc**2 + uy**2
        # --- relaxation step, centers: a, gy
        Dxux = np.diff(ux, axis=0) / h; Dxgx = np.diff(gx, axis=0) / h; Dxb = np.diff(b, axis=0) / h
        an = (a - q * (Dxux - Dy(uy) + cc * (Dxgx - Dy(gy))) + (dt / e) * (uxc**2 - uy**2) / 2) / (1 + dt * r_a / e**2)
        if new:
            gyn = (gy - q * (4 * Dy(T) + kp * (Dxb - Dy(a))) + (dt / e) * (4 * uy * T * fT - e * q2 * uy)) / (1 + dt * rG / e**2)
        else:
            gyn = (gy - q * 4 * Dy(T) + (dt / e) * 4 * uy * T) / (1 + dt / e**2)
        # --- interior faces: b, gx
        rhof = av(rho); Tf = av(T); uyf = av(uy); uxf = ux[1:-1]
        bn = b.copy(); gxn = gx.copy()
        rb = (1 + e * rhof) if new else 1.0
        bn[1:-1] = (b[1:-1] - q * (np.diff(uy, axis=0) / h + Dy(ux[1:-1]) + cc * (np.diff(gy, axis=0) / h + Dy(gx[1:-1])))
                    + (dt / e) * uxf * uyf) / (1 + dt * rb / e**2)
        if new:
            rGf = 1 + e * rhof - 2 * e * Tf; q2f = uxf**2 + uyf**2
            gxn[1:-1] = (gx[1:-1] - q * (4 * np.diff(T, axis=0) / h + kp * (np.diff(a, axis=0) / h + Dy(b[1:-1])))
                         + (dt / e) * (4 * uxf * Tf * (1 - 2 * e * Tf) - e * q2f * uxf)) / (1 + dt * rGf / e**2)
        else:
            gxn[1:-1] = (gx[1:-1] - q * 4 * np.diff(T, axis=0) / h + (dt / e) * 4 * uxf * Tf) / (1 + dt / e**2)
        # --- wall faces
        pbar = np.mean(rho + T)
        for wall, (i0, i1, f, s) in enumerate(((0, 1, 0, -1), (N - 1, N - 2, N, 1))):
            aw = 1.5 * a[i0] - 0.5 * a[i1]; gyw = 1.5 * gy[i0] - 0.5 * gy[i1]; rw = 1.5 * rho[i0] - 0.5 * rho[i1]
            Tw_ = 1.5 * T[i0] - 0.5 * T[i1]
            if new:
                if data == 'full':
                    Ts = Tw_ + aw / 2
                    c = uw[wall] - e * (1 - K) * dTw[wall] + e * pbar * uw[wall]
                    cT = Tw[wall] + e * (1 - zs) * duw[wall] + e * ((pbar - Ts) * Tw[wall] + uw[wall]**2 / 4)
                elif data == 'lin':
                    c = uw[wall] - e * (1 - K) * dTw[wall]; cT = Tw[wall] + e * (1 - zs) * duw[wall]
                else:
                    c = uw[wall]; cT = Tw[wall]
            else:
                c = uw[wall] + e * K * dTw[wall]; cT = Tw[wall] - e * zs * duw[wall]
                if data == 'nl':     # conversion momentum/energy -> velocity/temperature, as for the second-order system
                    c = c + e * (pbar - Tw[wall]) * uw[wall]
                    cT = cT + e * ((pbar - Tw[wall]) * Tw[wall] + uw[wall]**2 / D)
            dgy = s * (gy[i0] - gy[i1]) / h; da = s * (a[i0] - a[i1]) / h          # one-sided d/dx at the wall
            ruw = (1 + e * rw) if new else 1.0; rGw = (1 + e * rw - 2 * e * Tw_) if new else 1.0
            # outward-normal form: s*b = alpha (u_wall + cc gy_w - c) -> u_wall = c - cc gy_w + s b/alpha
            # d_x u_y at the wall face (one-sided, half cell): s*(u_wall - u_c)*2/h ... written for b-update
            bn[f] = (b[f] - q * (s * (2 / h) * ((c - cc * gyw) - uy[i0]) + cc * (dgy + Dy(gx[f])))) / \
                    (1 + dt * ruw / e**2 + q * (2 / h) * ia)
            gxn[f] = (gx[f] - q * (s * (8 / h) * ((cT - cc * 2 * aw) - T[i0]) + kp * (da + Dy(b[f])))) / \
                     (1 + dt * rGw / e**2 + q * (8 / h) * ib)
        a, gy, b, gx = an, gyn, bn, gxn
        # --- predictor
        uxs = ux.copy(); uxs[1:-1] = ux[1:-1] - q * (np.diff(a, axis=0) / h + Dy(b[1:-1])); uxs[0] = uxs[-1] = 0
        uys = uy - q * (np.diff(b, axis=0) / h - Dy(a))
        Ts = T - (q / 2) * (np.diff(gx, axis=0) / h + Dy(gy))
        # --- acoustic step
        Dus = np.diff(uxs, axis=0) / h + Dy(uys)
        rh = np.fft.fft(rho + Ts - 2 * q * Dus, axis=1)
        ph = np.stack([sla.lu_solve(LU[m], rh[:, m]) for m in range(Ny)], 1); p = np.fft.ifft(ph, axis=1).real
        uxn = uxs.copy(); uxn[1:-1] = uxs[1:-1] - q * np.diff(p, axis=0) / h
        uyn = uys - q * Dy(p)
        Du = np.diff(uxn, axis=0) / h + Dy(uyn)
        rhon = rho - q * Du; Tn = Ts - q * Du
        if n % 2000 == 0 or n == nsteps - 1:
            ch = max(np.abs(Tn - T).max(), np.abs(uyn - uy).max(), np.abs(uxn - ux).max()) / dt
            if verbose: print(f'    step {n} t={n*dt:.3f} change/dt={ch:.2e} ({time.time()-t0:.0f}s)', flush=True)
            if ch < tol and n > 0:
                rho, T, ux, uy = rhon, Tn, uxn, uyn; break
        rho, T, ux, uy = rhon, Tn, uxn, uyn
    return dict(xc=xc, xf=np.linspace(0, 1, N + 1), y=y, rho=rho, T=T, uy=uy, ux=ux, state=(rho, T, uy, a, gy, ux, b, gx), change=ch)

def at(res, q, xs):
    """interpolate field q to points xs (all y), cubic in x."""
    from scipy.interpolate import interp1d
    xg = res['xf'] if q == 'ux' else res['xc']
    return interp1d(xg, res[q], axis=0, kind='cubic')(xs)
