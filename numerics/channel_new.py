"""Linear validation of the second-order system with Grad-form wall conditions (d = 2),
channel 0<x<1, Fourier mode e^{i(ky+omega t)}, exact mode solutions; reference: linearized BGK.
Wall condition (outward normal nu):
   u_nu = 0,  (Th nu)_tau = alpha (u_tau + G_tau/(d+2) - c),  G_nu = beta (T + 2 Th_nunu/(d+2) - c_T)
   c = u_w - eps (1-K) d_tau T_w,  c_T = T_w + eps (4/(d+2) - zeta_s) d_tau . u_w   (calibrated)
"""
import numpy as np, scipy.linalg as sla, sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from channel_unsteady import bgk_channel_t, relax_channel_t
from milne import kramers, jump
from creep import creep
from strainjump import strain_jump
D = 2

def relax_new_t(eps, k, om, alpha, beta, cK, cS, uw=(0, 0), Tw=(0, 0), xs=None, coupling=True):
    """cK, cS: data coefficients, c = u_w - eps cK ik T_w, c_T = T_w + eps cS ik u_w."""
    ik = 1j * k; cc = 0.25 if coupling else 0.0; kp = 2.0 if coupling else 0.0
    E = np.zeros((8, 8), complex); F = np.zeros((8, 8), complex)
    E[0, 1] = 1; F[0, 0] = -1j * om * eps; F[0, 2] = -ik
    E[1, [4, 0, 3]] = 1; F[1, 1] = -1j * om * eps; F[1, 5] = -ik
    E[2, 5] = 1; F[2, 2] = -1j * om * eps; F[2, 4] = ik; F[2, [0, 3]] = -ik
    E[3, 1] = 1; E[3, 6] = 0.5; F[3, 3] = -1j * om * eps; F[3, 2] = -ik; F[3, 7] = -0.5 * ik
    # a = Th_xx: i om a + (ux' - ik uy + cc (gx' - ik gy))/eps = -a/eps^2
    E[4, 1] = 1; E[4, 6] = cc; F[4, 4] = -1j * om * eps - 1 / eps; F[4, 2] = ik; F[4, 7] = cc * ik
    # b = Th_xy: i om b + (uy' + ik ux + cc (gy' + ik gx))/eps = -b/eps^2
    E[5, 2] = 1; E[5, 7] = cc; F[5, 5] = -1j * om * eps - 1 / eps; F[5, 1] = -ik; F[5, 6] = -cc * ik
    # gx: i om gx + (4 T' + kp (a' + ik b))/eps = -gx/eps^2
    E[6, 3] = 4; E[6, 4] = kp; F[6, 6] = -1j * om * eps - 1 / eps; F[6, 5] = -kp * ik
    # gy: i om gy + (4 ik T + kp (b' - ik a))/eps = -gy/eps^2
    E[7, 5] = kp; F[7, 7] = -1j * om * eps - 1 / eps; F[7, 3] = -4 * ik; F[7, 4] = kp * ik
    lam, R = sla.eig(F, E)
    fin = np.where(np.isfinite(lam) & (np.abs(lam) < 1e12))[0]; lam, R = lam[fin], R[:, fin]
    L = np.where(lam.real <= 0)[0]; Rr = np.where(lam.real > 0)[0]
    modes = lambda x: np.hstack([R[:, L] * np.exp(lam[L] * x), R[:, Rr] * np.exp(lam[Rr] * (x - 1))])
    m = len(lam); rows, rhs = [], []
    for x0, s in ((0.0, -1.0), (1.0, 1.0)):
        wall = int(x0); M = modes(x0)
        c = uw[wall] - eps * cK * ik * Tw[wall]; cT = Tw[wall] + eps * cS * ik * uw[wall]
        rows.append(M[1]); rhs.append(0)
        # (Th nu)_tau = s b ;  G_tau = gy ;  G_nu = s gx ;  Th_nunu = a
        rows.append(s * M[5] - alpha * (M[2] + cc * M[7])); rhs.append(-alpha * c)
        rows.append(s * M[6] - beta * (M[3] + 2 * cc * M[4])); rhs.append(-beta * cT)
    A = np.array(rows); co = np.linalg.lstsq(A, np.array(rhs, complex), rcond=None)[0]
    res = np.linalg.norm(A @ co - np.array(rhs))
    out = {x: dict(uy=(modes(x) @ co)[2], T=(modes(x) @ co)[3]) for x in xs}
    return out, res, m

if __name__ == "__main__":
    k = np.pi; xs = list(np.linspace(0.25, 0.75, 11)); chi = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    zu, zT, Kc, zs = kramers(chi, 32)[0], jump(chi, D, 32)[0], creep(chi, 32)[0], strain_jump(chi, 32, 2)[0]
    a, b = 1 / zu, (D + 2) / zT; aG, bG = np.sqrt(2 / np.pi) * chi / (2 - chi), np.sqrt(2 / np.pi) * (D + 1) * chi / (2 - chi)
    print(f"chi={chi} zeta_u={zu:.6f} zeta_T={zT:.6f} K={Kc:.6f} zeta_s={zs:.6f}")
    # consistency: without coupling the new routine must reproduce the old one
    o1, _, _ = relax_new_t(0.02, k, 2 * np.pi, a, b, -Kc, -zs, uw=(1, 0), xs=xs, coupling=False)
    o2, _, _ = relax_channel_t(0.02, k, 2 * np.pi, a, b, Kc, zs, uw=(1, 0), xs=xs)
    print("check (coupling off = old routine):", max(abs(o1[x]['uy'] - o2[x]['uy']) for x in xs))
    for om in (0.0, 2 * np.pi):
        print(f"\nomega = {om/np.pi:.0f} pi : rel. max error on [0.25,0.75] (A: u_y, T_ind | B: T, u_creep); abs errors of the O(eps) effects")
        for eps in (0.05, 0.02, 0.01, 0.005, 0.0025):
            line = f" {eps:7.4f}"
            for case in (dict(uw=(1, 0)), dict(Tw=(1, 0))):
                kin, rk = bgk_channel_t(eps, k, om, chi, **case, xs=xs)
                for lab, args in (('G13', (aG, bG, 0.0, 0.0)), ('cal', (a, b, 1 - Kc, 4 / (D + 2) - zs))):
                    rel, rr, m = relax_new_t(eps, k, om, *args, **case, xs=xs)
                    errs = []
                    for q in (('uy', 'T') if 'uw' in case else ('T', 'uy')):
                        ref = np.array([kin[x][q] for x in xs]); val = np.array([rel[x][q] for x in xs])
                        errs.append(np.max(np.abs(val - ref)) / np.max(np.abs(ref)))
                    errs.append(np.max(np.abs(val - ref)))
                    line += f" | {lab} {errs[0]:.1e} {errs[1]:.1e} ({errs[2]:.1e})"
            print(line + f"  m={m}", flush=True)
