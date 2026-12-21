"""Half-space (Milne/Kramers) problems for the linearized BGK operator
in the scaling of Dimarco et al. (tau = 1, Maxwellian with unit variance).
Velocity v_x discretized by symmetric half-range Gauss quadrature
(weight m(v) = exp(-v^2/2)/sqrt(2 pi)); the other velocity components are
integrated out exactly (velocity dimension D).
Layer variable eta = x/eps, wall at eta=0, gas in eta>0.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
import scipy.linalg as sla

from functools import lru_cache
@lru_cache(None)
def halfrange_gauss(n, vmax=14.0, nfine=4000):
    """n-point Gauss rule on (0,inf) for weight exp(-v^2/2)/sqrt(2pi) (Stieltjes + Golub-Welsch)."""
    x, w = leggauss(nfine)
    x = 0.5 * vmax * (x + 1); w = 0.5 * vmax * w * np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
    a = np.zeros(n); b = np.zeros(n)
    p_prev = np.zeros_like(x); p = np.ones_like(x)
    nrm_prev = 1.0
    for k in range(n):
        nrm = np.sum(w * p * p)
        a[k] = np.sum(w * x * p * p) / nrm
        if k > 0:
            b[k] = nrm / nrm_prev
        p_next = (x - a[k]) * p - (b[k] if k > 0 else 0) * p_prev
        p_prev, p, nrm_prev = p, p_next, nrm
    J = np.diag(a) + np.diag(np.sqrt(b[1:]), 1) + np.diag(np.sqrt(b[1:]), -1)
    lam, vec = np.linalg.eigh(J)
    wts = vec[0, :]**2 * np.sum(w)   # total mass 1/2
    return lam, wts

def velocity_grid(nhalf):
    vp, wp = halfrange_gauss(nhalf)
    v = np.concatenate([-vp[::-1], vp]); w = np.concatenate([wp[::-1], wp])
    return v, w

# ---------------------------------------------------------------- shear (Kramers)
def kramers(chi, nhalf=24):
    """Slip coefficient zeta: u(0^+ extrapolated) = eps*zeta * du/dn  (tau=1).
    f = v_y * phi(eta, v_x);  v phi' = ubar - phi,  ubar = sum w phi."""
    v, w = velocity_grid(nhalf); n = len(v)
    C = np.outer(np.ones(n), w) - np.eye(n)
    K = C / v[:, None]
    lam, R = np.linalg.eig(K)
    dec = np.where(lam.real < -1e-9)[0]
    Rd = R[:, dec]
    inc = np.where(v > 0)[0]; ref = n - 1 - inc        # index of -v
    # unknowns: c (decaying modes), s (slip).  phi(0) = s*1 - v + Rd c
    # BC: phi(inc) - (1-chi) phi(ref) = 0
    A = np.hstack([Rd[inc] - (1 - chi) * Rd[ref],
                   (1 - (1 - chi)) * np.ones((len(inc), 1))])
    rhs = -(-v[inc] - (1 - chi) * (-v[ref]))
    sol, res, rk, sv = np.linalg.lstsq(A, rhs.astype(complex), rcond=None)
    resid = np.linalg.norm(A @ sol - rhs)
    return sol[-1].real, resid, len(dec)

# ---------------------------------------------------------------- temperature jump
def jump(chi, D=3, nhalf=24):
    """Jump coefficient zeta_T: T(0 extrapolated) - T_w = eps*zeta_T * dT/dn (tau=1).
    f = a(eta,v_x) + b(eta,v_x) (|v_perp|^2-(D-1))/2."""
    v, w = velocity_grid(nhalf); n = len(v); I = np.eye(n); one = np.ones(n)
    # moments
    Mrho = np.hstack([w, 0 * w]); Mu = np.hstack([v * w, 0 * w])
    MT = np.hstack([(v**2 - 1) * w, (D - 1) * w]) / D
    Pa = np.outer(one, Mrho) + np.outer(v, Mu) + 0.5 * np.outer(v**2 - 1, MT)
    Pb = np.outer(one, MT)
    P = np.vstack([Pa, Pb])
    C = P - np.eye(2 * n)
    if D == 1:
        raise ValueError
    V = np.concatenate([v, v])
    K = C / V[:, None]
    lam, R = np.linalg.eig(K)
    dec = np.where(lam.real < -1e-9)[0]
    Rd = R[:, dec]
    inc = np.where(v > 0)[0]; ref = n - 1 - inc
    # far field at eta=0 with theta=T_s:  a = -Ts + (v^2-1)Ts/2 - v(v^2-3)/2 ;  b = Ts - v
    a_T = -1 + (v**2 - 1) / 2;  a_0 = -v * (v**2 - 3) / 2
    b_T = one;                  b_0 = -v
    # unknowns: c, Ts, sigma_w
    nd = len(dec)
    rows = []; rhs = []
    # a-BC
    Aa = np.hstack([Rd[:n][inc] - (1 - chi) * Rd[:n][ref],
                    (a_T[inc] - (1 - chi) * a_T[ref])[:, None],
                    -chi * np.ones((len(inc), 1))])
    ra = -(a_0[inc] - (1 - chi) * a_0[ref])
    Ab = np.hstack([Rd[n:][inc] - (1 - chi) * Rd[n:][ref],
                    (b_T[inc] - (1 - chi) * b_T[ref])[:, None],
                    np.zeros((len(inc), 1))])
    rb = -(b_0[inc] - (1 - chi) * b_0[ref])
    # zero mass flux at wall
    Am = np.hstack([(Mu @ Rd)[None, :], np.array([[Mu[:n] @ a_T]]), np.zeros((1, 1))])
    rm = np.array([-(Mu[:n] @ a_0)])
    A = np.vstack([Aa, Ab, Am]); r = np.concatenate([ra, rb, rm])
    sol = np.linalg.lstsq(A, r.astype(complex), rcond=None)[0]
    resid = np.linalg.norm(A @ sol - r)
    return sol[nd].real, resid, nd

if __name__ == "__main__":
    for nh in (8, 16, 24, 32):
        print("nhalf", nh, "kramers chi=1:", kramers(1.0, nh), " jump D=3:", jump(1.0, 3, nh), " D=2:", jump(1.0, 2, nh))
