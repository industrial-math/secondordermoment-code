"""Temperature jump driven by normal strain (stagnation-point flow at a stretching wall), D = 2.
Wall at x=0 with tangential velocity u_w = -y, T_w = 0; far field u = (x, -y) (div-free), so d_n u_n = 1.
f = -y v_y + eps h(eta, v),  v_x h' = Ph - h + v_y^2.
D=2: h = a(eta,v_x) + b(eta,v_x) (v_y^2-1)/2,
  v a' = rho + v u_x + (v^2-1)T/2 - a + 1,   v b' = T - b + 2,   T = (sum (v^2-1) a w + sum b w)/2
far field: a = eta v + rho_s + T_s (v^2-1)/2 - (v^2-1),  b = T_s + 2.
Result d3 = T_s:  T - T_w = eps * d3 * d_n u_n   (tau = 1).
"""
import numpy as np, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from milne import velocity_grid

def strain_jump(chi, nhalf=32, D=2):
    """general D: wall velocity u_perp = -x_perp/(D-1) (axisymmetric stretching), source |v_perp|^2/(D-1)."""
    v, w = velocity_grid(nhalf); n = len(v); one = np.ones(n); z = 0 * w
    Mrho = np.hstack([w, z]); Mu = np.hstack([v * w, z]); MT = np.hstack([(v**2 - 1) * w, (D - 1) * w]) / D
    P = np.vstack([np.outer(one, Mrho) + np.outer(v, Mu) + 0.5 * np.outer(v**2 - 1, MT), np.outer(one, MT)])
    V = np.concatenate([v, v]); K = (P - np.eye(2 * n)) / V[:, None]
    lam, R = np.linalg.eig(K)
    dec = np.where(lam.real < -1e-9)[0]; Rd = R[:, dec]; nd = len(dec)
    inc = np.where(v > 0)[0]; ref = n - 1 - inc
    # far field at eta = 0:  a = rho_s + T_s (v^2-1)/2 - (v^2-1) ; b = T_s + 2
    a_rho, a_T, a_0 = one, (v**2 - 1) / 2, -(v**2 - 1)
    b_rho, b_T, b_0 = z, one, 2.0 / (D - 1) * one
    # unknowns: c (nd), rho_s, T_s, sigma
    Aa = np.hstack([Rd[:n][inc] - (1 - chi) * Rd[:n][ref],
                    (a_rho[inc] - (1 - chi) * a_rho[ref])[:, None], (a_T[inc] - (1 - chi) * a_T[ref])[:, None],
                    -chi * np.ones((len(inc), 1))])
    ra = -(a_0[inc] - (1 - chi) * a_0[ref])
    Ab = np.hstack([Rd[n:][inc] - (1 - chi) * Rd[n:][ref], np.zeros((len(inc), 1)),
                    (b_T[inc] - (1 - chi) * b_T[ref])[:, None], np.zeros((len(inc), 1))])
    rb = -(b_0[inc] - (1 - chi) * b_0[ref])
    A = np.vstack([Aa, Ab]); r = np.concatenate([ra, rb])
    sol = np.linalg.lstsq(A, r.astype(complex), rcond=None)[0]
    return sol[nd + 1].real, np.linalg.norm(A @ sol - r)

if __name__ == "__main__":
    for chi in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        d2, r2 = strain_jump(chi, 32, 2); d3, r3 = strain_jump(chi, 32, 3); d3b = strain_jump(chi, 24, 3)[0]
        print(f"chi={chi:.1f}  d3(D=2)={d2: .6f}  d3(D=3)={d3: .6f}  (D=3, 2x24: {d3b: .6f})  resid {max(r2,r3):.1e}")
