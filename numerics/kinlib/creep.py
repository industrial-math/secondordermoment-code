"""(1) Thermal-creep half-space problem for linearized BGK (scaling of Dimarco et al., tau=1).
    Wall at rest with temperature T_w = y (unit tangential gradient), gas in eta = x/eps > 0.
    f = F0(y,v) + eps*h,  F0 = -y + (|v|^2-D)/2 y  (satisfies the wall condition exactly),
    h = v_y [ A(eta,v_x) + B(eta,v_x) (v_y^2+|v_z|^2-(D-1))/2 ],
      v A' = u_y - A - (v^2-3)/2,   v B' = -B - 1,   u_y = sum w A + sum w B,
    far field A -> K - (v^2-3)/2, B -> -1 ;  K = creep coefficient: u_y(0, extrapolated) = eps*K*dT_w/dy.
    (Independent of the velocity dimension D >= 2.)
(2) Plane Poiseuille flow between diffuse/Maxwell plates x=0,1 driven by a pressure gradient:
    kinetic: v phi' + P = (ubar - phi)/eps, exact particular solution
    phi_p = q(x) - eps v q' + eps^2 v^2 q'',  q'' = P/eps ; relaxation: -eps u'' = -P with slip BC.
"""
import numpy as np, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from milne import velocity_grid, kramers

def creep(chi, nhalf=32):
    v, w = velocity_grid(nhalf); n = len(v); one = np.ones(n); I = np.eye(n)
    M = np.block([[np.outer(one, w) - I, np.outer(one, w)], [np.zeros((n, n)), -I]])
    V = np.concatenate([v, v]); K = M / V[:, None]
    lam, R = np.linalg.eig(K)
    dec = np.where(lam.real < -1e-9)[0]; Rd = R[:, dec]
    inc = np.where(v > 0)[0]; ref = n - 1 - inc
    A_K = one; A_0 = -(v**2 - 3) / 2; B_0 = -one
    Aa = np.hstack([Rd[:n][inc] - (1 - chi) * Rd[:n][ref], (A_K[inc] - (1 - chi) * A_K[ref])[:, None]])
    ra = -(A_0[inc] - (1 - chi) * A_0[ref])
    Ab = np.hstack([Rd[n:][inc] - (1 - chi) * Rd[n:][ref], np.zeros((len(inc), 1))])
    rb = -(B_0[inc] - (1 - chi) * B_0[ref])
    A = np.vstack([Aa, Ab]); r = np.concatenate([ra, rb])
    sol = np.linalg.lstsq(A, r.astype(complex), rcond=None)[0]
    return sol[-1].real, np.linalg.norm(A @ sol - r)

def poiseuille_kinetic(eps, chi, nhalf=32, P=None):
    """flow rate Q = int_0^1 ubar dx, pressure gradient P = -eps (so that Q ~ 1/12)."""
    if P is None: P = -eps
    v, w = velocity_grid(nhalf); n = len(v); L = 1.0 / eps
    Kmat = (np.outer(np.ones(n), w) - np.eye(n)) / v[:, None]
    lam, R = np.linalg.eig(Kmat)
    dl = np.where(lam.real < -1e-9)[0]; dr = np.where(lam.real > 1e-9)[0]
    c2 = P / eps
    def at(x):     # columns: q1, q0, left modes, right modes ; plus particular part
        eta = x / eps
        cols = np.column_stack([x - eps * v, np.ones(n)]).astype(complex)
        Ml = R[:, dl] * np.exp(lam[dl] * eta); Mr = R[:, dr] * np.exp(lam[dr] * (eta - L))
        part = c2 / 2 * x**2 - eps * v * c2 * x + eps**2 * v**2 * c2
        return np.hstack([cols, Ml, Mr]), part
    (M0, p0), (M1, p1) = at(0.0), at(1.0)
    inc0 = np.where(v > 0)[0]; ref0 = n - 1 - inc0; inc1 = np.where(v < 0)[0]; ref1 = n - 1 - inc1
    A = np.vstack([M0[inc0] - (1 - chi) * M0[ref0], M1[inc1] - (1 - chi) * M1[ref1]])
    r = -np.concatenate([p0[inc0] - (1 - chi) * p0[ref0], p1[inc1] - (1 - chi) * p1[ref1]])
    c = np.linalg.lstsq(A, r.astype(complex), rcond=None)[0]
    res = np.linalg.norm(A @ c - r)
    q1, q0 = c[0], c[1]; cl = c[2:2 + len(dl)]; cr = c[2 + len(dl):]
    # Q = int ubar = int (q + eps^2 c2) + sum_k c_k (w.R_k) int e^{...}
    Q = c2 / 6 + q1 / 2 + q0 + eps**2 * c2
    Q += np.sum(cl * (w @ R[:, dl]) * eps * (np.exp(lam[dl] * L) - 1) / lam[dl])
    Q += np.sum(cr * (w @ R[:, dr]) * eps * (1 - np.exp(-lam[dr] * L)) / lam[dr])
    return Q.real, res

def poiseuille_relax(eps, alpha, P=None):
    if P is None: P = -eps
    # u = P/(2 eps)(x^2-x) + C,  C = -P/(2 alpha)  (alpha=inf: no-slip)
    C = 0.0 if alpha == np.inf else -P / (2 * alpha)
    return -P / (12 * eps) + C

if __name__ == "__main__":
    print("thermal creep K(chi) (scaled units):")
    Ks = {}
    for chi in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        K, r = creep(chi); K24 = creep(chi, 24)[0]; Ks[chi] = K
        print(f"  chi={chi:.1f}  K={K:.6f}   (2x24 nodes: {K24:.6f})  resid {r:.1e}")
    print("  K(1)/2 =", Ks[1.0] / 2, " (Sone BGK: -K1 = 0.6463 expected if conversion factor is 2)")
    print("\nPlane Poiseuille flow, chi=1: flow rate Q, rel. error of relaxation vs BGK")
    zu = kramers(1.0, 32)[0]; aG = np.sqrt(2 / np.pi)
    print("  eps     Q_BGK        no-slip    Grad       Milne     | (Q_BGK-Q_Milne)/eps^2")
    for eps in (0.2, 0.1, 0.05, 0.02, 0.01, 0.005):
        Qk, res = poiseuille_kinetic(eps, 1.0)
        e = lambda a: abs(poiseuille_relax(eps, a) - Qk) / Qk
        print(f"  {eps:5.3f}  {Qk:.6e}  {e(np.inf):.2e}   {e(aG):.2e}   {e(1/zu):.2e}  | {(Qk-poiseuille_relax(eps,1/zu))/eps**2: .4f}   resid {res:.0e}")
