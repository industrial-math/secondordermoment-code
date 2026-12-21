"""Time-harmonic version of the 2D channel test (d = 2): all fields ~ e^{i(ky + omega t)}.
 * BGK:        i omega f + (1/eps)(v_x f' + i k v_y f) = (Pf - f)/eps^2
 * relaxation: full linearized system (rescaled), i omega U + (1/eps)(A_x U' + i k A_y U) = -(1/eps^2) S U,
   S = diag(0,0,0,0,1,1,1,1); A_x singular -> generalized eigenproblem (F, E), finite eigenvalues = modes.
Wall conditions (calibrated, full):  u_x = 0,
   x=0: -Theta~_xy = alpha (u_y - u_w - eps K ik T_w),  -Gamma~_x = beta (T - T_w + eps d3 ik u_w)
   x=1: +Theta~_xy = alpha (...),                      +Gamma~_x = beta (...)
"""
import numpy as np, scipy.linalg as sla, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from channel2d import vgrid, relax_channel
from milne import kramers, jump
from creep import creep
from strainjump import strain_jump
D = 2

def bgk_channel_t(eps, k, om, chi, uw=(0, 0), Tw=(0, 0), nh=16, ny=20, xs=None):
    vx, vy, w, nx_, ny_ = vgrid(nh, ny); n = len(vx)
    e2 = (vx**2 + vy**2 - 2) / 2
    Phi = np.stack([np.ones(n), vx, vy, e2], 1); P = Phi @ (Phi * w[:, None]).T
    Kmat = ((P - np.eye(n)) / eps - 1j * k * np.diag(vy) - 1j * om * eps * np.eye(n)) / vx[:, None]
    lam, R = np.linalg.eig(Kmat)
    L = np.where(lam.real <= 0)[0]; Rr = np.where(lam.real > 0)[0]
    modes = lambda x: np.hstack([R[:, L] * np.exp(lam[L] * x), R[:, Rr] * np.exp(lam[Rr] * (x - 1))])
    M0, M1 = modes(0.0), modes(1.0); m = n
    idx = np.arange(n).reshape(nx_, ny_); refl = idx[::-1, :].ravel()
    rows, rhs = [], []
    for M, inc, wall in ((M0, np.where(vx > 0)[0], 0), (M1, np.where(vx < 0)[0], 1)):
        fw = vy * uw[wall] + e2 * Tw[wall]
        blk = np.zeros((len(inc), m + 2), complex); blk[:, :m] = M[inc] - (1 - chi) * M[refl[inc]]; blk[:, m + wall] = -chi
        rows.append(blk); rhs.append(chi * fw[inc])
        # (no zero-mass-flux constraint: in the unsteady case the wall density sigma is fixed by the
        #  impermeability of the full Maxwell condition, which is imposed through the incoming half;
        #  we impose zero normal mass flux explicitly as well)
        mf = np.zeros((1, m + 2), complex); mf[0, :m] = (w * vx) @ M; rows.append(mf); rhs.append(np.zeros(1))
    A = np.vstack(rows); r = np.concatenate(rhs)
    c = np.linalg.lstsq(A, r, rcond=None)[0]; res = np.linalg.norm(A @ c - r)
    out = {}
    for x in xs:
        f = modes(x) @ c[:m]
        out[x] = dict(ux=(w * vx) @ f, uy=(w * vy) @ f, T=(w * e2) @ f)
    return out, res

def relax_channel_t(eps, k, om, alpha, beta, Kc, d3, uw=(0, 0), Tw=(0, 0), xs=None):
    # U = (rho, ux, uy, T, a=Th_xx, b=Th_xy, gx, gy);  Theta~ = [[a,b],[b,-a]]
    ik = 1j * k
    E = np.zeros((8, 8), complex); F = np.zeros((8, 8), complex)
    # rho: i om rho + (ux' + ik uy)/eps = 0
    E[0, 1] = 1; F[0, 0] = -1j * om * eps; F[0, 2] = -ik
    # ux: i om ux + (a' + ik b + (rho+T)')/eps = 0
    E[1, [4, 0, 3]] = 1; F[1, 1] = -1j * om * eps; F[1, 5] = -ik
    # uy: i om uy + (b' - ik a + ik(rho+T))/eps = 0      [(div Theta)_y = d_x b + d_y(-a)]
    E[2, 5] = 1; F[2, 2] = -1j * om * eps; F[2, 4] = ik; F[2, [0, 3]] = -ik
    # T: i om T + (ux' + ik uy)/eps + (gx' + ik gy)/(2 eps) = 0     (2/(eps d) = 1/eps for d=2)
    E[3, 1] = 1; E[3, 6] = 0.5; F[3, 3] = -1j * om * eps; F[3, 2] = -ik; F[3, 7] = -0.5 * ik
    # a: i om a + (ux' - ik uy)/eps = -a/eps^2      [D_xx = 2 d_x ux - div u = ux' - ik uy]
    E[4, 1] = 1; F[4, 4] = -1j * om * eps - 1 / eps; F[4, 2] = ik
    # b: i om b + (uy' + ik ux)/eps = -b/eps^2
    E[5, 2] = 1; F[5, 5] = -1j * om * eps - 1 / eps; F[5, 1] = -ik
    # gx: i om gx + 4 T'/eps = -gx/eps^2
    E[6, 3] = 4; F[6, 6] = -1j * om * eps - 1 / eps
    # gy: i om gy + 4 ik T/eps = -gy/eps^2   (algebraic)
    F[7, 7] = -1j * om * eps - 1 / eps; F[7, 3] = -4 * ik
    lam, R = sla.eig(F, E)
    fin = np.where(np.isfinite(lam) & (np.abs(lam) < 1e12))[0]
    lam, R = lam[fin], R[:, fin]
    L = np.where(lam.real <= 0)[0]; Rr = np.where(lam.real > 0)[0]
    modes = lambda x: np.hstack([R[:, L] * np.exp(lam[L] * x), R[:, Rr] * np.exp(lam[Rr] * (x - 1))])
    m = len(lam); rows, rhs = [], []
    for x0, s in ((0.0, -1.0), (1.0, 1.0)):
        wall = int(x0); M = modes(x0)
        rows.append(M[1]); rhs.append(0)                                  # u_x = 0
        cv = uw[wall] + eps * Kc * ik * Tw[wall]
        rows.append(s * M[5] - alpha * M[2]); rhs.append(-alpha * cv)      # s*Th_xy = alpha(u_y - cv)
        Tweff = Tw[wall] - eps * d3 * ik * uw[wall]
        rows.append(s * M[6] - beta * M[3]); rhs.append(-beta * Tweff)    # s*G_x = beta(T - Tweff)
    A = np.array(rows); c = np.linalg.lstsq(A, np.array(rhs, complex), rcond=None)[0]
    res = np.linalg.norm(A @ c - np.array(rhs))
    out = {x: dict(ux=(modes(x) @ c)[1], uy=(modes(x) @ c)[2], T=(modes(x) @ c)[3]) for x in xs}
    return out, res, m

if __name__ == "__main__":
    k = np.pi; xs = list(np.linspace(0.25, 0.75, 11)); chi = 1.0
    zu, zT, Kc, d3 = kramers(chi, 32)[0], jump(chi, D, 32)[0], creep(chi, 32)[0], strain_jump(chi, 32, 2)[0]
    a, b = 1 / zu, (D + 2) / zT
    # consistency: omega = 0 against closed-form Stokes solution
    for case in (dict(uw=(1, 0)), dict(Tw=(1, 0))):
        o, res, m = relax_channel_t(0.02, k, 0.0, a, b, Kc, d3, **case, xs=xs)
        o2 = relax_channel(0.02, k, a, b, Kc, **case, xs=xs, d3=d3)
        print("omega=0 check", case, "modes", m, "max diff u_y, T:",
              max(abs(o[x]['uy'] - o2[x]['uy']) for x in xs), max(abs(o[x]['T'] - o2[x]['T']) for x in xs), "resid", res)
    grad = (np.sqrt(2 / np.pi) * chi / (2 - chi), np.sqrt(2 / np.pi) * (D + 1) * chi / (2 - chi))
    for om in (2 * np.pi, 20 * np.pi):
        print(f"\nomega = {om/np.pi:.0f} pi   (max rel. error, x in [0.25,0.75])")
        for cname, case in (('A wall velocity', dict(uw=(1, 0))), ('B wall temperature', dict(Tw=(1, 0)))):
            print(f"  {cname}:   eps   | Grad: u_y  T        | calibrated full: u_y  T  | resid kin")
            for eps in (0.05, 0.02, 0.01, 0.005, 0.0025):
                kin, rk = bgk_channel_t(eps, k, om, chi, **case, xs=xs)
                line = f"   {eps:7.4f} |"
                for (al, be, K_, d_) in ((grad[0], grad[1], 0, 0), (a, b, Kc, d3)):
                    rel, rr, m = relax_channel_t(eps, k, om, al, be, K_, d_, **case, xs=xs)
                    for q in ('uy', 'T'):
                        ref = np.array([kin[x][q] for x in xs]); val = np.array([rel[x][q] for x in xs])
                        line += f" {np.max(np.abs(val - ref)) / np.max(np.abs(ref)):.2e}"
                    line += "  |"
                print(line + f" {rk:.0e}", flush=True)
