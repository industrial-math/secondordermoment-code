"""Linear time-harmonic channel (d = 2, chi = 1), fields ~ e^{i(ky + omega t)}, exact in x by mode decomposition:
BGK (discrete ordinates, as kinlib/channel_unsteady.py, with the moments Th_xx, Th_xy, Gam_x added), the calibrated
second-order system (as channel_new.relax_new_t, all eight components returned) and linearized NSF with first-order
kinetic slip, jump, creep and strain-driven jump (the conditions of nsf2d.py, linearized; smode 'dnun' or 'data').
NSF is written as the same first-order system with the relaxation equations replaced by the algebraic closures
Th = -eps D(u), Gam = -eps (d+2) grad T (no time derivative, no Burnett coupling)."""
import numpy as np, scipy.linalg as sla, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from channel_unsteady import vgrid
from milne import kramers, jump
from creep import creep
from strainjump import strain_jump
D=2
def bgk(eps, k, om, chi, uw=(0,0), Tw=(0,0), nh=16, ny=20, xs=()):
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
        mf = np.zeros((1, m + 2), complex); mf[0, :m] = (w * vx) @ M; rows.append(mf); rhs.append(np.zeros(1))
    A = np.vstack(rows); r = np.concatenate(rhs)
    c = np.linalg.lstsq(A, r, rcond=None)[0]
    out = {}
    v2 = vx**2+vy**2
    for x in xs:
        f = modes(x) @ c[:m]
        out[x] = dict(ux=(w*vx)@f, uy=(w*vy)@f, T=(w*e2)@f, b=(w*vx*vy)@f, gx=2*(w*vx*(v2-4)/2)@f, a=(w*(vx**2-vy**2)/2)@f)
    return out

def macro(eps, k, om, model, alpha, beta, K, zs, uw=(0,0), Tw=(0,0), xs=(), smode='dnun'):
    """model 'cal' (eq:model, calibrated Grad-form conditions) or 'nsf' (linearized NSF, kinetic slip)."""
    ik = 1j*k; new = model == 'cal'; cc = 0.25 if new else 0.0; kp = 2.0 if new else 0.0
    rt = -1j*om*eps if new else 0.0
    E = np.zeros((8, 8), complex); F = np.zeros((8, 8), complex)
    E[0, 1] = 1; F[0, 0] = -1j*om*eps; F[0, 2] = -ik
    E[1, [4, 0, 3]] = 1; F[1, 1] = -1j*om*eps; F[1, 5] = -ik
    E[2, 5] = 1; F[2, 2] = -1j*om*eps; F[2, 4] = ik; F[2, [0, 3]] = -ik
    E[3, 1] = 1; E[3, 6] = 0.5; F[3, 3] = -1j*om*eps; F[3, 2] = -ik; F[3, 7] = -0.5*ik
    E[4, 1] = 1; E[4, 6] = cc; F[4, 4] = rt - 1/eps; F[4, 2] = ik; F[4, 7] = cc*ik
    E[5, 2] = 1; E[5, 7] = cc; F[5, 5] = rt - 1/eps; F[5, 1] = -ik; F[5, 6] = -cc*ik
    E[6, 3] = 4; E[6, 4] = kp; F[6, 6] = rt - 1/eps; F[6, 5] = -kp*ik
    E[7, 5] = kp; F[7, 7] = rt - 1/eps; F[7, 3] = -4*ik; F[7, 4] = kp*ik
    lam, R = sla.eig(F, E)
    fin = np.where(np.isfinite(lam) & (np.abs(lam) < 1e12))[0]; lam, R = lam[fin], R[:, fin]
    L = np.where(lam.real <= 0)[0]; Rr = np.where(lam.real > 0)[0]
    modes = lambda x: np.hstack([R[:, L]*np.exp(lam[L]*x), R[:, Rr]*np.exp(lam[Rr]*(x-1))])
    m = len(lam); rows, rhs = [], []
    for x0, s in ((0.0, -1.0), (1.0, 1.0)):
        wall = int(x0); M = modes(x0)
        rows.append(M[1]); rhs.append(0)
        if new:
            c = uw[wall] - eps*(1-K)*ik*Tw[wall]; cT = Tw[wall] + eps*(4/(D+2)-zs)*ik*uw[wall]
            rows.append(s*M[5] - alpha*(M[2] + cc*M[7])); rhs.append(-alpha*c)
            rows.append(s*M[6] - beta*(M[3] + 2*cc*M[4])); rhs.append(-beta*cT)
        else:
            rows.append(s*M[5] - alpha*M[2]); rhs.append(-alpha*(uw[wall] + eps*K*ik*Tw[wall]))
            if smode == 'data':
                rows.append(s*M[6] - beta*M[3]); rhs.append(-beta*(Tw[wall] - eps*zs*ik*uw[wall]))
            else:   # S = d_n u_n = u_x' = -i om eps rho - ik u_y
                rows.append(s*M[6] - beta*M[3] + beta*eps*zs*(-1j*om*eps*M[0] - ik*M[2])); rhs.append(-beta*Tw[wall])
    A = np.array(rows); co = np.linalg.lstsq(A, np.array(rhs, complex), rcond=None)[0]
    res = np.linalg.norm(A @ co - np.array(rhs))
    names = ('rho','ux','uy','T','a','b','gx','gy')
    out = {}
    for x in xs:
        v = modes(x) @ co; out[x] = {nm: v[i] for i, nm in enumerate(names)}
    return out, res

def coeffs(chi=1.0):
    zu, zT, Kc, zs = kramers(chi, 32)[0], jump(chi, D, 32)[0], creep(chi, 32)[0], strain_jump(chi, 32, 2)[0]
    return 1/zu, (D+2)/zT, Kc, zs
