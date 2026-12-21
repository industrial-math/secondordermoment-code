"""Knudsen-layer jump of the wall stress and wall heat flux (linearized BGK, Maxwell wall, velocity dimension 2).
In the steady state, conservation of momentum and energy gives for the layer parts (superscript L)
    d_x Th_xy^L = -d_y (p - Th_xx)^L,    d_x Gam_x^L = -d_y Gam_y^L      (div u = 0, p = rho + T),
so the wall values of BGK exceed those of its bulk solution, extended to the wall, by
    Th_xy(0) - Th_xy^bulk(0) = eps^2 d_y [ A_T d_n T + A_s d_n u_n ],
    Gam_x(0) - Gam_x^bulk(0) = eps^2 d_y [ B_u d_n u_tau + B_K d_tau T_w ],
with A = int_0^inf (p - Th_xx)^L d eta and B = int_0^inf Gam_y^L d eta for the half-space problems with unit driving:
temperature jump (A_T), strain-driven jump (A_s), Kramers (B_u), thermal creep (B_K).  Parity: the Kramers and creep
layers are odd in v_y (no p - Th_xx), the jump and strain layers even (no Gam_y).  For d = 2:
    p - Th_xx = <v_y^2 g>,   Gam_y = <v_y (|v|^2 - 4) g>.
Wall at x = 0, inward normal n = e_x, tangential direction y; scaling of Dimarco et al. (tau = 1).
Usage: python3 layerflux.py   (prints the coefficients for chi = 1, 0.5, 0.1 and nhalf = 24, 32)."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from milne import velocity_grid

def _modes(K):
    lam, R = np.linalg.eig(K)
    dec = np.where(lam.real < -1e-9)[0]
    return lam[dec], R[:, dec]

def _integral(lam, Rd, c):
    """int_0^inf of the layer part sum_k c_k R_k e^{lam_k eta}  (per velocity node)."""
    return Rd @ (c * (-1.0 / lam))

def kramers_B(chi, nhalf=32):
    """g = v_y phi(eta, v_x), phi ~ zeta + eta - v; Gam_y^L = int (v^2 - 1) phi^L m dv."""
    v, w = velocity_grid(nhalf); n = len(v)
    K = (np.outer(np.ones(n), w) - np.eye(n)) / v[:, None]
    lam, Rd = _modes(K)
    inc = np.where(v > 0)[0]; ref = n - 1 - inc
    A = np.hstack([Rd[inc] - (1 - chi) * Rd[ref], chi * np.ones((len(inc), 1))])
    rhs = -(-v[inc] - (1 - chi) * (-v[ref]))
    sol = np.linalg.lstsq(A, rhs.astype(complex), rcond=None)[0]
    c = sol[:-1]; res = np.linalg.norm(A @ sol - rhs)
    phiI = _integral(lam, Rd, c)
    return (w @ ((v**2 - 1) * phiI)).real, sol[-1].real, res

def creep_B(chi, nhalf=32):
    """h = v_y [A + B (v_y^2 - 1)/2]; Gam_y^L = int [(v^2 - 1) A^L + (v^2 + 2) B^L] m dv."""
    v, w = velocity_grid(nhalf); n = len(v); one = np.ones(n); I = np.eye(n)
    M = np.block([[np.outer(one, w) - I, np.outer(one, w)], [np.zeros((n, n)), -I]])
    V = np.concatenate([v, v]); lam, Rd = _modes(M / V[:, None])
    inc = np.where(v > 0)[0]; ref = n - 1 - inc
    A_K = one; A_0 = -(v**2 - 3) / 2; B_0 = -one
    Aa = np.hstack([Rd[:n][inc] - (1 - chi) * Rd[:n][ref], (A_K[inc] - (1 - chi) * A_K[ref])[:, None]])
    ra = -(A_0[inc] - (1 - chi) * A_0[ref])
    Ab = np.hstack([Rd[n:][inc] - (1 - chi) * Rd[n:][ref], np.zeros((len(inc), 1))])
    rb = -(B_0[inc] - (1 - chi) * B_0[ref])
    A = np.vstack([Aa, Ab]); r = np.concatenate([ra, rb])
    sol = np.linalg.lstsq(A, r.astype(complex), rcond=None)[0]; res = np.linalg.norm(A @ sol - r)
    I_ = _integral(lam, Rd, sol[:-1])
    return (w @ ((v**2 - 1) * I_[:n] + (v**2 + 2) * I_[n:])).real, sol[-1].real, res

def _even_problem(chi, nhalf, far):
    """Jump-type problems, D = 2: f = a + b (v_y^2 - 1)/2; far field a = a_0 + sum_j s_j a_j, b = b_0 + sum_j s_j b_j,
    unknown scalars s_j and wall density sigma; returns (int (a^L + b^L) m, s, residual)."""
    v, w = velocity_grid(nhalf); n = len(v); one = np.ones(n); z = 0 * w; D = 2
    Mrho = np.hstack([w, z]); Mu = np.hstack([v * w, z]); MT = np.hstack([(v**2 - 1) * w, (D - 1) * w]) / D
    P = np.vstack([np.outer(one, Mrho) + np.outer(v, Mu) + 0.5 * np.outer(v**2 - 1, MT), np.outer(one, MT)])
    V = np.concatenate([v, v]); lam, Rd = _modes((P - np.eye(2 * n)) / V[:, None])
    inc = np.where(v > 0)[0]; ref = n - 1 - inc
    a0, b0, cols, massflux = far(v, one, z)
    bc = lambda f: f[inc] - (1 - chi) * f[ref]
    Aa = [Rd[:n][inc] - (1 - chi) * Rd[:n][ref]] + [bc(a)[:, None] for a, b in cols] + [-chi * np.ones((len(inc), 1))]
    Ab = [Rd[n:][inc] - (1 - chi) * Rd[n:][ref]] + [bc(b)[:, None] for a, b in cols] + [np.zeros((len(inc), 1))]
    rows = [np.hstack(Aa), np.hstack(Ab)]; r = [-bc(a0), -bc(b0)]
    if massflux:
        rows.append(np.hstack([(Mu @ Rd)[None, :]] + [np.array([[Mu[:n] @ a]]) for a, b in cols] + [np.zeros((1, 1))]))
        r.append(np.array([-(Mu[:n] @ a0)]))
    A = np.vstack(rows); r = np.concatenate(r)
    sol = np.linalg.lstsq(A, r.astype(complex), rcond=None)[0]; res = np.linalg.norm(A @ sol - r)
    nd = Rd.shape[1]; I_ = _integral(lam, Rd, sol[:nd])
    return (w @ (I_[:n] + I_[n:])).real, sol[nd:].real, res

def jump_A(chi, nhalf=32):
    """temperature jump: far field a = -th + (v^2-1) th/2 - v(v^2-3)/2, b = th - v, th = zeta_T + eta (unit d_n T)."""
    far = lambda v, one, z: (-v * (v**2 - 3) / 2, -v, [(-1 + (v**2 - 1) / 2, one)], True)
    val, s, res = _even_problem(chi, nhalf, far)
    return val, s[0], res

def strain_A(chi, nhalf=32):
    """strain-driven jump (stagnation flow at a stretching wall, d_n u_n = 1): far field
    a = rho_s + T_s (v^2-1)/2 - (v^2-1), b = T_s + 2 (layer variable part eta v cancels in the BC)."""
    far = lambda v, one, z: (-(v**2 - 1), 2.0 * one, [(one, z), ((v**2 - 1) / 2, one)], False)
    val, s, res = _even_problem(chi, nhalf, far)
    return val, s[1], res

def coefficients(chi, nhalf=32):
    return dict(A_T=jump_A(chi, nhalf)[0], A_s=strain_A(chi, nhalf)[0],
                B_u=kramers_B(chi, nhalf)[0], B_K=creep_B(chi, nhalf)[0])

if __name__ == "__main__":
    for chi in (1.0, 0.5, 0.1):
        for nh in (24, 32):
            AT, zT, r1 = jump_A(chi, nh); As, zs, r2 = strain_A(chi, nh)
            Bu, zu, r3 = kramers_B(chi, nh); BK, Kc, r4 = creep_B(chi, nh)
            print(f"chi={chi:.1f} nhalf={nh}: A_T={AT: .6f} A_s={As: .6f} B_u={Bu: .6f} B_K={BK: .6f}"
                  f" | check zeta_T={zT:.6f} zeta_s={zs:.6f} zeta_u={zu:.6f} K={Kc:.6f} | resid {max(r1, r2, r3, r4):.1e}")
