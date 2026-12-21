"""Nonlinear periodic test, d = 2 (1D in x, 2D velocity): BGK with nu = 1 + eps*rho
versus the relaxation system of DKKPTZ and the second-order system (eq:model).
All solvers: Fourier in x, ETDRK4 (Cox-Matthews) in time with the stiff linear part exact.
Variables: g with f = M0 (1 + eps g); moments rho, u, T (energy), Th~ = <A g>, G~ = 2<B g>.
"""
import numpy as np, scipy.linalg as sla
from numpy.polynomial.hermite_e import hermegauss

D = 2

# ---------------- ETDRK4 -----------------
def phis_scalar(z):
    """phi_1..3 of complex array z via contour integral (Kassam-Trefethen)."""
    M = 64; r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    Z = z[..., None] + r
    p1 = np.mean((np.exp(Z) - 1) / Z, -1)
    p2 = np.mean((np.exp(Z) - 1 - Z) / Z**2, -1)
    p3 = np.mean((np.exp(Z) - 1 - Z - Z**2 / 2) / Z**3, -1)
    big = np.abs(z) > 1.0                       # direct formulas where safe
    zb = z[big]; e = np.exp(zb)
    p1[big] = (e - 1) / zb; p2[big] = (e - 1 - zb) / zb**2; p3[big] = (e - 1 - zb - zb**2 / 2) / zb**3
    return np.exp(z), p1, p2, p3

def phis_matrix(Z):
    n = Z.shape[0]; Aug = np.zeros((4 * n, 4 * n), complex)
    Aug[:n, :n] = Z; Aug[:n, n:2*n] = np.eye(n); Aug[n:2*n, 2*n:3*n] = np.eye(n); Aug[2*n:3*n, 3*n:] = np.eye(n)
    E = sla.expm(Aug)
    return E[:n, :n], E[:n, n:2*n], E[:n, 2*n:3*n], E[:n, 3*n:]

class ETD:
    """u' = L u + N(u), L block-diagonal in Fourier: L given per mode either as scalars (shape (K, n))
    or as matrices (shape (K, n, n))."""
    def __init__(self, L, h, diag):
        self.diag = diag; self.h = h
        if diag:
            E, p1, p2, p3 = phis_scalar(h * L); E2, q1, _, _ = phis_scalar(h * L / 2)
            self.E, self.E2, self.Q = E, E2, h / 2 * q1
            self.f1 = h * (p1 - 3 * p2 + 4 * p3); self.f2 = h * (p2 - 2 * p3); self.f3 = h * (-p2 + 4 * p3)
        else:
            K, n, _ = L.shape
            self.E = np.zeros_like(L); self.E2 = np.zeros_like(L); self.Q = np.zeros_like(L)
            self.f1 = np.zeros_like(L); self.f2 = np.zeros_like(L); self.f3 = np.zeros_like(L)
            for k in range(K):
                E, p1, p2, p3 = phis_matrix(h * L[k]); E2, q1, _, _ = phis_matrix(h * L[k] / 2)
                self.E[k], self.E2[k], self.Q[k] = E, E2, h / 2 * q1
                self.f1[k] = h * (p1 - 3 * p2 + 4 * p3); self.f2[k] = h * (p2 - 2 * p3); self.f3[k] = h * (-p2 + 4 * p3)
    def ap(self, M, v):
        return M * v if self.diag else np.einsum('kij,kj->ki', M, v)
    def step(self, u, N):
        Nu = N(u); a = self.ap(self.E2, u) + self.ap(self.Q, Nu); Na = N(a)
        b = self.ap(self.E2, u) + self.ap(self.Q, Na); Nb = N(b)
        c = self.ap(self.E2, a) + self.ap(self.Q, 2 * Nb - Nu); Nc = N(c)
        return self.ap(self.E, u) + self.ap(self.f1, Nu) + 2 * self.ap(self.f2, Na + Nb) + self.ap(self.f3, Nc)

# ---------------- grids -----------------
def vgrid(nv):
    x, w = hermegauss(nv); w = w / np.sqrt(2 * np.pi)
    VX, VY = np.meshgrid(x, x, indexing='ij'); W = np.outer(w, w)
    return VX.ravel(), VY.ravel(), W.ravel()

def maxw_ratio(eps, rho, u, T, vx, vy):
    """m = (M[f]/M0 - 1)/eps on the grid (x, v)."""
    rf = 1 + eps * rho; ux, uy = eps * u[0] / rf, eps * u[1] / rf
    Tf = 1 + eps * T / rf - eps**2 * (u[0]**2 + u[1]**2) / (D * rf**2)
    X = (-((vx[None] - ux[:, None])**2 + (vy[None] - uy[:, None])**2) / (2 * Tf[:, None]) + (vx[None]**2 + vy[None]**2) / 2)
    R = rf[:, None] / Tf[:, None]**(D / 2) * np.exp(X)
    return (R - 1) / eps

# ---------------- BGK -----------------
def run_bgk(eps, init, tend, h, Nx=64, nv=16):
    vx, vy, w = vgrid(nv); x = np.arange(Nx) / Nx; k = 2 * np.pi * np.fft.fftfreq(Nx, 1 / Nx)
    rho, u, T = init(x)
    g = maxw_ratio(eps, rho, u, T, vx, vy)
    L = -1j * k[:, None] * vx[None] / eps - 1 / eps**2 + 0 * vy[None]
    def moments(g):
        rho = g @ w; u = np.array([g @ (w * vx), g @ (w * vy)]); T = g @ (w * (vx**2 + vy**2)) / D - rho
        return rho, u, T
    Phi = np.stack([np.ones_like(vx), vx, vy, vx**2 + vy**2], 1); G = Phi.T @ (Phi * w[:, None])
    def conserve(m, g):          # discrete conservation: moments of m equal those of g exactly
        lam = np.linalg.solve(G, ((g - m) * w) @ Phi .T if False else (((g - m) * w) @ Phi).T).T
        return m + lam @ Phi.T
    def N(gh):
        g = np.fft.ifft(gh, axis=0).real; rho, u, T = moments(g); m = conserve(maxw_ratio(eps, rho, u, T, vx, vy), g)
        return np.fft.fft(m / eps**2 + rho[:, None] * (m - g) / eps, axis=0)
    et = ETD(L, h, True); gh = np.fft.fft(g, axis=0); n = int(round(tend / h))
    for _ in range(n):
        gh = et.step(gh, N)
    g = np.fft.ifft(gh, axis=0).real; rho, u, T = moments(g)
    A = ((vx**2 - vy**2) / 2, vx * vy); B = (vx * (vx**2 + vy**2 - 4) / 2, vy * (vx**2 + vy**2 - 4) / 2)
    return dict(x=x, rho=rho, ux=u[0], uy=u[1], T=T, a=g @ (w * A[0]), b=g @ (w * A[1]),
                gx=2 * g @ (w * B[0]), gy=2 * g @ (w * B[1]))

def bgk_initial_fluxes(eps, init, x, nv=16):
    vx, vy, w = vgrid(nv); rho, u, T = init(x); m = maxw_ratio(eps, rho, u, T, vx, vy)
    A = ((vx**2 - vy**2) / 2, vx * vy); B = (vx * (vx**2 + vy**2 - 4) / 2, vy * (vx**2 + vy**2 - 4) / 2)
    return m @ (w * A[0]), m @ (w * A[1]), 2 * m @ (w * B[0]), 2 * m @ (w * B[1])

# ---------------- relaxation systems -----------------
def run_relax(eps, init, tend, h, Nx=64, coupling=True, rate=True, cubic=True, T2=True, alg=False):
    """U = (rho, ux, uy, T, a=Th_xx, b=Th_xy, gx, gy). coupling/rate/cubic/T2 switch the new terms;
    all False = system of DKKPTZ."""
    x = np.arange(Nx) / Nx; k = 2 * np.pi * np.fft.fftfreq(Nx, 1 / Nx)
    c = 1.0 / (D + 2) if coupling else 0.0; kap = 2.0 if coupling else 0.0
    L = np.zeros((Nx, 8, 8), complex)
    for j, kk in enumerate(k):
        ik = 1j * kk; Lk = np.zeros((8, 8), complex)
        Lk[0, 1] = -ik / eps
        Lk[1, 4] = -ik / eps; Lk[1, 0] = -ik / eps; Lk[1, 3] = -ik / eps
        Lk[2, 5] = -ik / eps
        Lk[3, 1] = -2 * ik / (eps * D); Lk[3, 6] = -ik / (eps * D)
        Lk[4, 1] = -ik / eps; Lk[4, 6] = -c * ik / eps; Lk[4, 4] = -1 / eps**2     # D(grad u)_xx = ux' (d=2)
        Lk[5, 2] = -ik / eps; Lk[5, 7] = -c * ik / eps; Lk[5, 5] = -1 / eps**2
        Lk[6, 3] = -(D + 2) * ik / eps; Lk[6, 4] = -kap * ik / eps; Lk[6, 6] = -1 / eps**2
        Lk[7, 5] = -kap * ik / eps; Lk[7, 7] = -1 / eps**2
        L[j] = Lk
    def N(Uh):
        U = np.fft.ifft(Uh, axis=0).real; rho, ux, uy, T, a, b, gx, gy = U.T
        r = rho if rate else 0 * rho; q = (ux**2 + uy**2)
        out = np.zeros_like(U)
        out[:, 4] = (eps * (ux**2 - uy**2) / 2 - eps * r * a) / eps**2
        out[:, 5] = (eps * ux * uy - eps * r * b) / eps**2
        cub = (2 / D) * eps**2 * q if cubic else 0 * q
        if alg and T2:   # algebraic form of (d+2) grad(T^2): rate 1+eps rho-2 eps T, source factor (1-2 eps T)
            out[:, 6] = (eps * (D + 2) * ux * T * (1 - 2 * eps * T) - cub * ux - eps * (r - 2 * T) * gx) / eps**2
            out[:, 7] = (eps * (D + 2) * uy * T * (1 - 2 * eps * T) - cub * uy - eps * (r - 2 * T) * gy) / eps**2
        else:
            out[:, 6] = (eps * (D + 2) * ux * T - cub * ux - eps * r * gx) / eps**2
            out[:, 7] = (eps * (D + 2) * uy * T - cub * uy - eps * r * gy) / eps**2
        Oh = np.fft.fft(out, axis=0)
        if T2 and not alg:
            Oh[:, 6] -= (D + 2) * 1j * k * np.fft.fft(T**2)
        return Oh
    rho, u, T = init(x); a, b, gx, gy = bgk_initial_fluxes(eps, init, x)
    U = np.stack([rho, u[0], u[1], T, a, b, gx, gy], 1)
    et = ETD(L, h, False); Uh = np.fft.fft(U, axis=0); n = int(round(tend / h))
    for _ in range(n):
        Uh = et.step(Uh, N)
    U = np.fft.ifft(Uh, axis=0).real
    return dict(x=x, rho=U[:, 0], ux=U[:, 1], uy=U[:, 2], T=U[:, 3], a=U[:, 4], b=U[:, 5], gx=U[:, 6], gy=U[:, 7])

def init_shear(x):
    T = np.cos(2 * np.pi * x) + 0.5 * np.sin(4 * np.pi * x)
    return -T, np.array([0 * x, np.sin(2 * np.pi * x)]), T

if __name__ == "__main__":
    import sys, time
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    tend = 0.05
    for h in (eps**2, eps**2 / 2):
        t0 = time.time()
        kb = run_bgk(eps, init_shear, tend, h, Nx=32, nv=12)
        rn = run_relax(eps, init_shear, tend, h, Nx=32)
        ro = run_relax(eps, init_shear, tend, h, Nx=32, coupling=False, rate=False, cubic=False, T2=False)
        err = lambda r, q: np.max(np.abs(r[q] - kb[q]))
        print(f"eps={eps} h={h:.2e}  new: uy {err(rn,'uy'):.3e} T {err(rn,'T'):.3e} | old: uy {err(ro,'uy'):.3e} T {err(ro,'T'):.3e}  ({time.time()-t0:.1f}s)", flush=True)
