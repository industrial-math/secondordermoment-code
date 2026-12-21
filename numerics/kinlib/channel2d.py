"""2D test: channel 0<x<1 between Maxwell walls, periodic in y with wavenumber k.
Wall data vary along the wall ~ e^{iky}: tangential wall velocity and/or wall temperature.
Steady linearized problems, Fourier mode in y, exact in x:
 * BGK (velocity dimension 2): v_x f' + i k v_y f = (Pf - f)/eps,
   discrete ordinates (half-range Gauss in v_x x Gauss-Hermite in v_y), mode decomposition.
 * relaxation system (d=2), steady + linearized: equivalent to Stokes (viscosity eps) + Laplace for T,
   solved in closed form with the wall conditions:
     u_nu = 0,  (Theta~ nu)_tau = alpha (u_tau - u_w - eps K dT_w/dtau),  Gamma~.nu = beta (T - T_w)
   (alpha, beta = inf -> no-slip / prescribed temperature).
"""
import numpy as np, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from milne import halfrange_gauss, kramers, jump
from creep import creep
from strainjump import strain_jump

D = 2
def vgrid(nh, ny):
    vp, wp = halfrange_gauss(nh)
    vx1 = np.concatenate([-vp[::-1], vp]); wx1 = np.concatenate([wp[::-1], wp])
    y, wy = np.polynomial.hermite_e.hermegauss(ny); wy = wy / np.sqrt(2 * np.pi)
    VX, VY = np.meshgrid(vx1, y, indexing='ij'); WX, WY = np.meshgrid(wx1, wy, indexing='ij')
    return VX.ravel(), VY.ravel(), (WX * WY).ravel(), len(vx1), ny

def bgk_channel(eps, k, chi, uw=(0, 0), Tw=(0, 0), nh=16, ny=20, xs=None):
    vx, vy, w, nx_, ny_ = vgrid(nh, ny); n = len(vx)
    e2 = (vx**2 + vy**2 - 2) / 2
    # projection P = sum_j phi_j phi_j^T W  with orthonormal phi: 1, vx, vy, e2
    Phi = np.stack([np.ones(n), vx, vy, e2], 1)
    P = Phi @ (Phi * w[:, None]).T
    Kmat = ((P - np.eye(n)) / eps - 1j * k * np.diag(vy)) / vx[:, None]
    lam, R = np.linalg.eig(Kmat)
    L = np.where(lam.real <= 0)[0]; Rr = np.where(lam.real > 0)[0]
    def modes(x):
        return np.hstack([R[:, L] * np.exp(lam[L] * x), R[:, Rr] * np.exp(lam[Rr] * (x - 1))])
    M0, M1 = modes(0.0), modes(1.0); m = n
    # reflection index: v -> (-vx, vy)
    idx = np.arange(n).reshape(nx_, ny_); refl = idx[::-1, :].ravel()
    inc0 = np.where(vx > 0)[0]; inc1 = np.where(vx < 0)[0]
    rows, rhs = [], []
    for M, inc, wall in ((M0, inc0, 0), (M1, inc1, 1)):
        fw = vy * uw[wall] + e2 * Tw[wall]               # wall Maxwellian (without density sigma)
        blk = np.zeros((len(inc), m + 2), complex)
        blk[:, :m] = M[inc] - (1 - chi) * M[refl[inc]]
        blk[:, m + wall] = -chi                           # sigma_wall
        rows.append(blk); rhs.append(chi * fw[inc])
        mf = np.zeros((1, m + 2), complex); mf[0, :m] = (w * vx) @ M   # zero normal mass flux
        rows.append(mf); rhs.append(np.zeros(1))
    A = np.vstack(rows); r = np.concatenate(rhs)
    c = np.linalg.lstsq(A, r, rcond=None)[0]
    res = np.linalg.norm(A @ c - r)
    out = {}
    for x in xs:
        f = modes(x) @ c[:m]
        out[x] = dict(rho=w @ f, ux=(w * vx) @ f, uy=(w * vy) @ f, T=(w * e2) @ f,
                      Txy=(w * vx * vy) @ f, Gx=(w * vx * (vx**2 + vy**2 - 4)) @ f)
    return out, res

def relax_channel(eps, k, alpha, beta, Kc, uw=(0, 0), Tw=(0, 0), xs=None, d3=0.0):
    """Stokes + Laplace with slip/jump/creep. psi = (A+Bx)e^{kx} + (C+Dx)e^{-kx}; u_x = ik psi, u_y = -psi'.
    T = E e^{kx} + F e^{-kx}."""
    ek = lambda x: np.exp(k * x); em = lambda x: np.exp(-k * x)
    def psi(x):   return np.array([ek(x), x * ek(x), em(x), x * em(x)])
    def dpsi(x):  return np.array([k * ek(x), (1 + k * x) * ek(x), -k * em(x), (1 - k * x) * em(x)])
    def d2psi(x): return np.array([k**2 * ek(x), (2 * k + k**2 * x) * ek(x), k**2 * em(x), (-2 * k + k**2 * x) * em(x)])
    # flow: unknowns A..D
    rows, rhs = [], []
    for x0, s in ((0.0, -1.0), (1.0, 1.0)):   # s = nu_x
        wall = int(x0)
        rows.append(psi(x0)); rhs.append(0)   # u_x = 0
        uy = -dpsi(x0); duy = -d2psi(x0)
        creepv = uw[wall] + eps * Kc * 1j * k * Tw[wall]
        if alpha == np.inf:
            rows.append(uy); rhs.append(creepv)
        else:   # Theta_xy = -eps u_y'  ;  s*Theta_xy = alpha (u_y - creepv)
            rows.append(-s * eps * duy - alpha * uy); rhs.append(-alpha * creepv)
    cf = np.linalg.solve(np.array(rows, complex), np.array(rhs, complex))
    # temperature
    rows, rhs = [], []
    for x0, s in ((0.0, -1.0), (1.0, 1.0)):
        wall = int(x0)
        Tv = np.array([ek(x0), em(x0)]); dT = np.array([k * ek(x0), -k * em(x0)])
        if beta == np.inf:
            rows.append(Tv); rhs.append(Tw[wall])
        else:   # Gamma_x = -eps (d+2) T' ; s*Gamma_x = beta (T - Tw)
            Tweff = Tw[wall] - eps * d3 * 1j * k * uw[wall]     # strain-driven jump (data)
            rows.append(-s * eps * (D + 2) * dT - beta * Tv); rhs.append(-beta * Tweff)
    ct = np.linalg.solve(np.array(rows, complex), np.array(rhs, complex))
    out = {}
    for x in xs:
        out[x] = dict(ux=1j * k * psi(x) @ cf, uy=-dpsi(x) @ cf, T=np.array([ek(x), em(x)]) @ ct,
                      Txy=-eps * (-d2psi(x) @ cf + 1j * k * 1j * k * psi(x) @ cf),
                      Gx=-eps * (D + 2) * np.array([k * ek(x), -k * em(x)]) @ ct)
    return out

def compare(eps, k, chi, case, bc, coefs, xs, kin):
    zu, zT, Kc, d3 = coefs; d3_ = 0.0
    if bc == 'noslip':  a, b, Kc_ = np.inf, np.inf, 0.0
    elif bc == 'grad':  a, b, Kc_ = np.sqrt(2/np.pi)*chi/(2-chi), np.sqrt(2/np.pi)*(D+1)*chi/(2-chi), 0.0
    elif bc == 'milne_nocreep': a, b, Kc_ = 1/zu, (D+2)/zT, 0.0
    elif bc == 'milne': a, b, Kc_ = 1/zu, (D+2)/zT, Kc
    elif bc == 'milne_full': a, b, Kc_, d3_ = 1/zu, (D+2)/zT, Kc, d3
    elif bc == 'grad_full': a, b, Kc_, d3_ = np.sqrt(2/np.pi)*chi/(2-chi), np.sqrt(2/np.pi)*(D+1)*chi/(2-chi), 0.5, 2.0/(D+1)
    rel = relax_channel(eps, k, a, b, Kc_, **case, xs=xs, d3=d3_)
    err = {}
    for q in ('uy', 'T'):
        ref = np.array([kin[x][q] for x in xs]); val = np.array([rel[x][q] for x in xs])
        scale = np.max(np.abs(ref))
        err[q] = np.max(np.abs(val - ref)) / scale if scale > 1e-14 else np.nan
    return err

if __name__ == "__main__":
    k = np.pi
    xs = list(np.linspace(0.25, 0.75, 11))
    for chi in (1.0, 0.5):
        coefs = (kramers(chi, 32)[0], jump(chi, D, 32)[0], creep(chi, 32)[0], strain_jump(chi, 32)[0])
        print(f"\n=== chi={chi}: zeta_u={coefs[0]:.5f} zeta_T(d=2)={coefs[1]:.5f} K={coefs[2]:.5f}")
        cases = {'A: wall velocity cos(ky)': dict(uw=(1, 0)), 'B: wall temperature cos(ky)': dict(Tw=(1, 0))}
        for cname, case in cases.items():
            print(f"  {cname}   max rel. error on x in [0.25,0.75]  (u_y | T)")
            print("   eps    no-slip            Grad               Milne(slip,jump)   +creep             +creep+strain-jump | resid")
            for eps in (0.1, 0.05, 0.02, 0.01, 0.005, 0.0025):
                kin, res = bgk_channel(eps, k, chi, **case, xs=xs)
                line = f"  {eps:5.3f} "
                for bc in ('noslip', 'grad', 'milne_nocreep', 'milne', 'milne_full'):
                    e = compare(eps, k, chi, case, bc, coefs, xs, kin)
                    line += f" {e['uy']:.2e} {e['T']:.2e} " if not np.isnan(e['T']) else f" {e['uy']:.2e}    --    "
                print(line + f"| {res:.0e}", flush=True)
