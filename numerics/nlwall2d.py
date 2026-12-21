"""2D steady nonlinear BGK (nu = rho_f, d = 2) in the channel 0<x<1, periodic in y (period 1), diffuse Maxwell walls
with y-dependent wall velocity (tangential) and temperature.
Transport: for each velocity, exact integration along characteristics between grid lines x_j -> x_{j+1}
(y-shift by Fourier phase), locally quadratic equilibrium along the characteristic, collision frequency frozen per segment.
Steady state = fixed point of the moments (rho,u,T on the grid) and wall densities; Newton (chord) with batched FD Jacobian.
"""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from milne import halfrange_gauss
D = 2

def graded_grid(eps, r, hmax, h0fac=1e-3):
    h = h0fac * eps; half = [0.0]
    while half[-1] < 0.5:
        half.append(half[-1] + h); h = min(h * r, hmax)
    half = np.array(half) * 0.5 / half[-1]
    return np.concatenate([half, 1 - half[::-1][1:]])

class BGK2D:
    def __init__(self, eps, walls, grid=(1.2, 0.01), Ny=12, nh=12, ny=12):
        """walls: dict uw0, Tw0, uw1, Tw1 = functions of y (tangential velocity, temperature perturbation)."""
        self.eps = eps
        x = graded_grid(eps, grid[0], grid[1])
        for _ in range(grid[2] if len(grid) > 2 else 0):      # nested refinement: insert midpoints
            x = np.sort(np.concatenate([x, 0.5 * (x[1:] + x[:-1])]))
        self.x = x; self.n = len(self.x); N = self.n - 1
        self.y = np.arange(Ny) / Ny; self.Ny = Ny; self.ky = 2 * np.pi * np.fft.fftfreq(Ny, 1 / Ny)
        vp, wp = halfrange_gauss(nh); vy, wy = np.polynomial.hermite_e.hermegauss(ny); wy = wy / np.sqrt(2 * np.pi)
        VX, VY = np.meshgrid(vp, vy, indexing='ij'); self.vx = VX.ravel(); self.vy = VY.ravel(); self.w = np.outer(wp, wy).ravel()
        self.W = {k: f(self.y) for k, f in walls.items()}
        x = self.x; self.c1a, self.c1b, self.c2, self.idx = [], [], [], []
        for j in range(N):
            ii = [j - 1, j, j + 1] if j >= 1 else [0, 1, 2]; xs = x[ii]
            def dw(xe):
                l1 = np.zeros(3); l2 = np.zeros(3)
                for a in range(3):
                    o = [b for b in range(3) if b != a]; den = np.prod([xs[a] - xs[b] for b in o])
                    l1[a] = ((xe - xs[o[0]]) + (xe - xs[o[1]])) / den; l2[a] = 2 / den
                return l1, l2
            a1, a2 = dw(x[j]); b1, _ = dw(x[j + 1])
            self.c1a.append(a1); self.c1b.append(b1); self.c2.append(a2); self.idx.append(ii)
        self.c1a = np.array(self.c1a); self.c1b = np.array(self.c1b); self.c2 = np.array(self.c2); self.idx = np.array(self.idx)
        # trapezoid in x times uniform in y: mass weights
        dx = np.diff(x); cw = np.zeros(self.n); cw[:-1] += dx / 2; cw[1:] += dx / 2
        self.cw = np.outer(cw, np.ones(Ny) / Ny)
        Pp = np.stack([np.ones_like(self.vx), self.vx, self.vy, self.vx**2 + self.vy**2], 1)
        self.Pp, self.Pn = Pp, Pp * np.array([1, -1, 1, 1])
        self.Gm = Pp.T @ (Pp * self.w[:, None]) + self.Pn.T @ (self.Pn * self.w[:, None])

    def mratio(self, rho, ux, uy, T, vx, vy):
        e = self.eps; rf = 1 + e * rho; uxf = e * ux / rf; uyf = e * uy / rf
        Tf = 1 + e * T / rf - e**2 * (ux**2 + uy**2) / (D * rf**2)
        X = -((vx - uxf[..., None])**2 + (vy - uyf[..., None])**2) / (2 * Tf[..., None]) + (vx**2 + vy**2) / 2
        return rf[..., None] / Tf[..., None]**(D / 2) * np.exp(X)

    def sweep(self, m, rho, gin, vx, vy, passes=3):
        """forward sweep in x for v_x>0, exact in each y-Fourier mode along the characteristic:
        v_x g_x + v_y g_y = (nubar(x)/eps)(m_eff - g),  m_eff = m + (eps rho~/nubar)(m - g)   (rho~ = rho - mean_y rho),
        the y-fluctuation of the collision frequency handled by a short inner iteration (contraction ~ eps rho~).
        Per cell: m_eff quadratic in x at fixed Fourier mode (3 grid lines), exact particular + homogeneous solution."""
        e = self.eps; x = self.x; ky = self.ky[:, None]
        rbar = rho.mean(axis=2); nub = 1 + e * rbar; rt = rho - rbar[..., None]
        beta = ky * (vy / vx)[None, :]                                    # (Ny, nv)
        gprev = m
        for p in range(passes):
            meff = m + (e * rt / nub[..., None])[..., None] * (m - gprev)
            Mh = np.fft.fft(meff, axis=2)
            gh = np.empty_like(Mh); gh[:, 0] = np.fft.fft(gin, axis=1)
            for j in range(self.n - 1):
                ii = self.idx[j]; dx = x[j + 1] - x[j]; mm = Mh[:, ii]
                m1a = np.einsum('k,bkyv->byv', self.c1a[j], mm); m1b = np.einsum('k,bkyv->byv', self.c1b[j], mm)
                m2 = np.einsum('k,bkyv->byv', self.c2[j], mm)
                kk = (0.5 * (nub[:, j] + nub[:, j + 1]))[:, None, None] / (e * vx[None, None, :])
                z = kk + 1j * beta[None]; fz = kk / z
                pa = fz * (Mh[:, j] - m1a / z + m2 / z**2); pb = fz * (Mh[:, j + 1] - m1b / z + m2 / z**2)
                gh[:, j + 1] = pb + (gh[:, j] - pa) * np.exp(-z * dx)
            gprev = np.fft.ifft(gh, axis=2).real
        return gprev

    def unpack(self, Z):
        n, Ny = self.n, self.Ny; B = Z.shape[0]; s = n * Ny
        f = lambda i: Z[:, i * s:(i + 1) * s].reshape(B, n, Ny)
        return f(0), f(1), f(2), f(3), Z[:, 4 * s:4 * s + Ny], Z[:, 4 * s + Ny:4 * s + 2 * Ny]

    def F(self, Z):
        e = self.eps; vx, vy, w = self.vx, self.vy, self.w; B = Z.shape[0]
        rho, ux, uy, T, s0, s1 = self.unpack(Z)
        mp = (self.mratio(rho, ux, uy, T, vx, vy) - 1) / e
        mn = (self.mratio(rho, ux, uy, T, -vx, vy) - 1) / e
        tgt = np.stack([rho, ux, uy, D * (rho + T)], -1)
        cur = mp @ (self.Pp * w[:, None]) + mn @ (self.Pn * w[:, None])
        lam = np.linalg.solve(self.Gm, (tgt - cur)[..., None])[..., 0]
        mp = mp + lam @ self.Pp.T; mn = mn + lam @ self.Pn.T
        W = self.W
        def gwall(s, uw, Tw, vxx):
            z = np.zeros((B, self.Ny))
            R = self.mratio(z, z, np.broadcast_to(uw, (B, self.Ny)), np.broadcast_to(Tw + e * uw**2 / D, (B, self.Ny)), vxx, vy)
            return ((1 + e * s[..., None]) * R - 1) / e, R
        gin0, R0 = gwall(s0, W['uw0'], W['Tw0'], vx)
        gin1, R1 = gwall(s1, W['uw1'], W['Tw1'], -vx)
        gp = self.sweep(mp, rho, gin0, vx, vy)
        gn = self.sweep(mn[:, ::-1], rho[:, ::-1], gin1, vx, vy)[:, ::-1]      # mirrored: x -> 1-x, v_x -> -v_x
        r = gp @ w + gn @ w; ux_ = gp @ (w * vx) - gn @ (w * vx); uy_ = gp @ (w * vy) + gn @ (w * vy)
        E = gp @ (w * (vx**2 + vy**2)) + gn @ (w * (vx**2 + vy**2)); T_ = E / D - r
        sw = np.sum(w * vx)
        def snew(gout, R):
            Fo = gout @ (w * vx); FR = R @ (w * vx)
            return ((e * Fo + sw) / FR - 1) / e
        s0n = snew(gn[:, 0], R0); s1n = snew(gp[:, -1], R1)
        self.last = (gp, gn)
        return np.concatenate([r.reshape(B, -1), ux_.reshape(B, -1), uy_.reshape(B, -1), T_.reshape(B, -1), s0n, s1n], 1)

    def nz(self): return 4 * self.n * self.Ny + 2 * self.Ny

    def solve(self, Z0, tol=1e-10, maxit=30, batch=48, verbose=True, J=None):
        nz = self.nz(); Z = Z0.copy(); cvec = np.zeros(nz); cvec[:self.n * self.Ny] = self.cw.ravel()
        A = None
        for it in range(maxit):
            G = self.F(Z[None])[0] - Z
            res = max(np.abs(G).max(), abs(cvec @ Z))
            if verbose: print(f'    newton {it}: residual {res:.2e}', flush=True)
            if res < tol: break
            if A is None:
                t0 = time.time(); h = 1e-6; Jm = np.empty((nz, nz))
                for s in range(0, nz, batch):
                    P = np.repeat(Z[None], min(batch, nz - s), 0); P[np.arange(P.shape[0]), s + np.arange(P.shape[0])] += h
                    Jm[:, s:s + P.shape[0]] = ((self.F(P) - P) - G[None]).T / h
                A = np.vstack([Jm, cvec]); del Jm
                Q, Rr = np.linalg.qr(A)
                if verbose: print(f'    Jacobian {nz}x{nz} in {time.time()-t0:.0f}s', flush=True)
            b = -np.concatenate([G, [cvec @ Z]])
            Z = Z + np.linalg.solve(Rr, Q.T @ b)
        self.res = res
        rho, ux, uy, T, s0, s1 = self.unpack(Z[None])
        return dict(x=self.x, y=self.y, rho=rho[0], ux=ux[0], uy=uy[0], T=T[0], Z=Z, res=res)

    def guess(self, fields):
        """fields: dict rho, ux, uy, T functions (x,y) -> arrays, e.g. from the relaxation solution."""
        X, Y = np.meshgrid(self.x, self.y, indexing='ij')
        parts = [fields[q](X, Y).ravel() for q in ('rho', 'ux', 'uy', 'T')]
        return np.concatenate(parts + [np.zeros(2 * self.Ny)])

# ---------- Fourier-block preconditioner from the linearization at rest, and Newton-Krylov ----------
def build_J0(eps, grid, Ny, nh, ny, delta=1e-6, batch=64):
    """complex blocks M_k (k = 0..Ny-1) of dF/dZ - I at Z=0 with zero wall data (translation invariant in y)."""
    z = lambda y: 0 * y
    B0 = BGK2D(eps, dict(uw0=z, Tw0=z, uw1=z, Tw1=z), grid=grid, Ny=Ny, nh=nh, ny=ny)
    n, Ny_ = B0.n, Ny; m = 4 * n + 2
    pat = sum(np.cos(2 * np.pi * k * B0.y) for k in range(Ny // 2 + 1)); phat = np.fft.fft(pat)
    def place(d):
        Z = np.zeros(B0.nz())
        if d < 4 * n:
            f, j = divmod(d, n); Z[f * n * Ny + j * Ny: f * n * Ny + (j + 1) * Ny] = delta * pat
        else:
            s = d - 4 * n; Z[4 * n * Ny + s * Ny: 4 * n * Ny + (s + 1) * Ny] = delta * pat
        return Z
    def to_blocks(R):            # R: (B, nz) -> (B, m, Ny) real array arranged [field*n + j, y]
        Bn = R.shape[0]
        main = R[:, :4 * n * Ny].reshape(Bn, 4, n, Ny).reshape(Bn, 4 * n, Ny)
        ss = R[:, 4 * n * Ny:].reshape(Bn, 2, Ny)
        return np.concatenate([main, ss], 1)
    F0 = B0.F(np.zeros((1, B0.nz())))
    M = np.zeros((Ny, m, m), complex)
    for s in range(0, m, batch):
        ds = list(range(s, min(s + batch, m)))
        P = np.stack([place(d) for d in ds]); R = (B0.F(P) - F0) - P
        Rh = np.fft.fft(to_blocks(R), axis=2) / (delta * phat)[None, None, :]     # (B, m, Ny)
        for b_, d in enumerate(ds):
            M[:, :, d] = Rh[b_].T
    return B0, M, to_blocks

def solve_nk(B, M, to_blocks, Z0, tol=1e-9, maxit=40, verbose=True, gmres_m=30):
    """Newton-Krylov (GMRES, right-preconditioned by the Fourier blocks M_k) with the mass constraint in k=0."""
    import scipy.sparse.linalg as spla
    n, Ny = B.n, B.Ny; m = 4 * n + 2; nz = B.nz()
    cw = np.concatenate([B.cw.sum(1) * Ny, np.zeros(3 * n + 2)])                # mass constraint on rho in mode 0
    LU = []
    for k in range(Ny):
        if k == 0:
            A0 = np.vstack([M[0], cw[None, :].astype(complex)]); LU.append(('ls', A0))
        else:
            LU.append(('lu', sla_lu(M[k])))
    def from_blocks(X):          # (m, Ny) -> nz vector
        return np.concatenate([X[:4 * n].reshape(4, n, Ny).ravel(), X[4 * n:].ravel()])
    def Pinv(r, extra=0.0):
        X = to_blocks(r[None])[0]; Xh = np.fft.fft(X, axis=1); Yh = np.zeros_like(Xh)
        for k in range(Ny):
            kind, obj = LU[k]
            if kind == 'ls':
                rhs = np.concatenate([Xh[:, 0], [extra * Ny]])
                Yh[:, 0] = np.linalg.lstsq(obj, rhs, rcond=None)[0]
            else:
                Yh[:, k] = lu_solve_(obj, Xh[:, k])
        return from_blocks(np.fft.ifft(Yh, axis=1).real)
    cmass = np.zeros(nz); cmass[:n * Ny] = B.cw.ravel()
    Z = Z0.copy()
    for it in range(maxit):
        G = B.F(Z[None])[0] - Z; mres = cmass @ Z
        res = max(np.abs(G).max(), abs(mres))
        if verbose: print(f'    NK {it}: residual {res:.2e}', flush=True)
        if res < tol: break
        h = 1e-7 / max(1e-12, 1.0)
        def Jv(v):
            return ((B.F((Z + h * v)[None])[0] - (Z + h * v)) - G) / h
        # right preconditioning: solve (J P^{-1}) w = -G, dZ = P^{-1} w
        op = spla.LinearOperator((nz, nz), matvec=lambda w: Jv(Pinv(w)))
        w, info = spla.gmres(op, -G, rtol=1e-3, restart=gmres_m, maxiter=1)
        dZ = Pinv(w, extra=-mres)
        Z = Z + dZ
    B.res = res
    rho, ux, uy, T, s0, s1 = B.unpack(Z[None])
    return dict(x=B.x, y=B.y, rho=rho[0], ux=ux[0], uy=uy[0], T=T[0], Z=Z, res=res)

import scipy.linalg as _sla
def sla_lu(A): return _sla.lu_factor(A)
def lu_solve_(lu, b): return _sla.lu_solve(lu, b)

def make_pinv(B, M, to_blocks):
    n, Ny = B.n, B.Ny; m = 4 * n + 2
    cw = np.concatenate([B.cw.sum(1) * Ny, np.zeros(3 * n + 2)])
    A0 = np.vstack([M[0], cw[None, :].astype(complex)])
    LU = [None] + [_sla.lu_factor(M[k]) for k in range(1, Ny)]
    def from_blocks(X):
        return np.concatenate([X[:4 * n].reshape(4, n, Ny).ravel(), X[4 * n:].ravel()])
    def Pinv(r, extra=0.0):
        X = to_blocks(r[None])[0]; Xh = np.fft.fft(X, axis=1); Yh = np.zeros_like(Xh)
        Yh[:, 0] = np.linalg.lstsq(A0, np.concatenate([Xh[:, 0], [extra * Ny]]), rcond=None)[0]
        for k in range(1, Ny): Yh[:, k] = _sla.lu_solve(LU[k], Xh[:, k])
        return from_blocks(np.fft.ifft(Yh, axis=1).real)
    return Pinv

def solve_chord(B, Pinv, Z0, tol=1e-9, maxit=60, verbose=True, anderson=6):
    """preconditioned fixed-point (chord) iteration Z <- Z - P^{-1} G with Anderson acceleration."""
    nz = B.nz(); cmass = np.zeros(nz); cmass[:B.n * B.Ny] = B.cw.ravel()
    Z = Z0.copy(); Xs, Rs = [], []
    for it in range(maxit):
        G = B.F(Z[None])[0] - Z; mres = cmass @ Z
        res = max(np.abs(G).max(), abs(mres))
        if verbose and (it % 5 == 0 or res < tol): print(f'    chord {it}: residual {res:.2e}', flush=True)
        if res < tol: break
        d = -Pinv(G, extra=-mres)                      # preconditioned residual (step)
        if anderson:
            Xs.append(Z.copy()); Rs.append(d.copy())
            if len(Xs) > anderson: Xs.pop(0); Rs.pop(0)
            if len(Xs) >= 2:
                dR = np.array([Rs[i + 1] - Rs[i] for i in range(len(Rs) - 1)]).T
                dX = np.array([Xs[i + 1] - Xs[i] for i in range(len(Xs) - 1)]).T
                gam = np.linalg.lstsq(dR, d, rcond=None)[0]
                Z = Z + d - (dX + dR) @ gam
                continue
        Z = Z + d
    B.res = res
    rho, ux, uy, T, s0, s1 = B.unpack(Z[None])
    return dict(x=B.x, y=B.y, rho=rho[0], ux=ux[0], uy=uy[0], T=T[0], Z=Z, res=res)

def solve_nk2(B, M, to_blocks, Z0, tol=1e-9, maxit=30, verbose=True, restart=60, inner_tol=1e-4):
    """Newton-GMRES for Gt(Z) = F(Z) - Z + (c.Z) r0 (mass constraint made square; r0 = uniform density residual),
    right-preconditioned by the Fourier blocks of the linearization at rest (exact rank-one update in mode 0)."""
    import scipy.sparse.linalg as spla
    n, Ny = B.n, B.Ny; m = 4 * n + 2; nz = B.nz()
    cw1 = B.cw.sum(1)                                    # x-weights times (1/Ny)*Ny
    cmass = np.zeros(nz); cmass[:n * Ny] = B.cw.ravel()
    r0 = np.zeros(nz); r0[:n * Ny] = 1.0
    M0 = M[0].copy(); M0[:n, :n] += np.outer(np.ones(n), cw1 / 1.0) / 1.0 * 1.0
    # in block coordinates: Gt_hat_0 = G_hat_0 + (sum_x cw1_x rho_hat_0(x)/Ny) * Ny * 1 = G_hat_0 + (cw1 . rho_hat_0)
    LU = [_sla.lu_factor(M0)] + [_sla.lu_factor(M[k]) for k in range(1, Ny)]
    def from_blocks(X):
        return np.concatenate([X[:4 * n].reshape(4, n, Ny).ravel(), X[4 * n:].ravel()])
    def Pinv(r):
        X = to_blocks(r[None])[0]; Xh = np.fft.fft(X, axis=1)
        Yh = np.stack([_sla.lu_solve(LU[k], Xh[:, k]) for k in range(Ny)], 1)
        return from_blocks(np.fft.ifft(Yh, axis=1).real)
    Gt = lambda Z: B.F(Z[None])[0] - Z + (cmass @ Z) * r0
    Z = Z0.copy()
    for it in range(maxit):
        G = Gt(Z); res = np.abs(G).max()
        if verbose: print(f'    NK {it}: residual {res:.2e}', flush=True)
        if res < tol: break
        h = 1e-7
        Jv = lambda v: (Gt(Z + h * v) - G) / h
        op = spla.LinearOperator((nz, nz), matvec=lambda w: Jv(Pinv(w)))
        w, info = spla.gmres(op, -G, rtol=inner_tol, restart=restart, maxiter=4)
        Z = Z + Pinv(w)
    B.res = res; B.mass = cmass @ Z
    rho, ux, uy, T, s0, s1 = B.unpack(Z[None])
    return dict(x=B.x, y=B.y, rho=rho[0], ux=ux[0], uy=uy[0], T=T[0], Z=Z, res=res)

def solve_nk3(B, M, to_blocks, Z0, tol=1e-11, maxit=20, verbose=True, restart=80, inner_tol=1e-6):
    """Newton-GMRES for the bordered system  G(Z) + lam*r0 = 0,  c.Z = 0  (unknowns Z, lam):
    r0 = uniform density residual absorbs the O(h^2) non-conservation of the discrete transport,
    c.Z = 0 fixes the mass. Right preconditioner: Fourier blocks of the linearization at rest, mode 0 bordered."""
    import scipy.sparse.linalg as spla
    n, Ny = B.n, B.Ny; m = 4 * n + 2; nz = B.nz()
    cmass = np.zeros(nz); cmass[:n * Ny] = B.cw.ravel()
    r0 = np.zeros(nz); r0[:n * Ny] = 1.0
    cw1 = B.cw.sum(1)                                     # mode-0 weights: c.Z = sum_x cw1 * rho_hat_0 / Ny
    Bord = np.zeros((m + 1, m + 1), complex); Bord[:m, :m] = M[0]
    Bord[:n, m] = Ny                                      # r0 in block coords: rho rows, mode 0 amplitude Ny
    Bord[m, :n] = cw1 / Ny
    LU = [_sla.lu_factor(Bord, overwrite_a=True)] + [_sla.lu_factor(M[k], overwrite_a=True, check_finite=False) for k in range(1, Ny)]
    del Bord
    def from_blocks(X):
        return np.concatenate([X[:4 * n].reshape(4, n, Ny).ravel(), X[4 * n:].ravel()])
    def Pinv(rv):                                         # rv = [r (nz), r_mass]
        r, rm = rv[:nz], rv[nz]
        X = to_blocks(r[None])[0]; Xh = np.fft.fft(X, axis=1); Yh = np.zeros_like(Xh)
        sol0 = _sla.lu_solve(LU[0], np.concatenate([Xh[:, 0], [rm]])); Yh[:, 0] = sol0[:m]
        for k in range(1, Ny): Yh[:, k] = _sla.lu_solve(LU[k], Xh[:, k])
        return np.concatenate([from_blocks(np.fft.ifft(Yh, axis=1).real), [sol0[m].real]])
    def Gfun(Zl):
        Z, lam = Zl[:nz], Zl[nz]
        return np.concatenate([B.F(Z[None])[0] - Z + lam * r0, [cmass @ Z]])
    Zl = np.concatenate([Z0, [0.0]])
    for it in range(maxit):
        G = Gfun(Zl); res = np.abs(G).max()
        if verbose: print(f'    NK3 {it}: residual {res:.2e}  lam {Zl[nz]:.2e}', flush=True)
        if res < tol: break
        h = 1e-5     # central differences: truncation O(h^2), round-off O(1e-16/h)
        def mv(w):
            p = Pinv(w); return (Gfun(Zl + h * p) - Gfun(Zl - h * p)) / (2 * h)
        op = spla.LinearOperator((nz + 1, nz + 1), matvec=mv)
        w, info = spla.gmres(op, -G, rtol=inner_tol, restart=restart, maxiter=5)
        Zl = Zl + Pinv(w)
    B.res = res; B.lam = Zl[nz]
    Z = Zl[:nz]; rho, ux, uy, T, s0, s1 = B.unpack(Z[None])
    return dict(x=B.x, y=B.y, rho=rho[0], ux=ux[0], uy=uy[0], T=T[0], Z=Z, res=res)
