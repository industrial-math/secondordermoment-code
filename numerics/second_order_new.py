"""Numerical check of Theorem 7.2 (paper 2: second-order system with Grad-form walls) (second-order estimate, linearized system), time-harmonic channel, d=2, case A:
u_w = e^{i(ky+wt)} at x=0, T_w = 0. Compare exact relaxation solution U^eps with U0 + eps*U1 from (7.7)."""
import numpy as np, sys
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'kinlib')); sys.path.insert(0, HERE)
from channel_new import relax_new_t
d = 2; k = np.pi; om = 2*np.pi; ik = 1j*k
zu, zT, Kc, zs = 1.437112, 1.955718, 0.766323, 0.844585
alpha, beta = 1/zu, (d+2)/zT
lam = np.sqrt(k**2 + 1j*om)
mus = np.array([k, -k, lam, -lam])

def stokes(bc0, bc1):
    """psi = sum c_j e^{mu_j x}; u_x = ik psi, u_y = -psi'. BCs: u_x=0, u_y=bc at x=0,1."""
    A = []; r = []
    for x0, b in ((0.0, bc0), (1.0, bc1)):
        e = np.exp(mus*x0)
        A.append(ik*e); r.append(0)
        A.append(-mus*e); r.append(b)
    c = np.linalg.solve(np.array(A), np.array(r, complex))
    def f(x):
        e = c*np.exp(mus*x)
        ux = ik*e.sum(); uy = -(mus*e).sum(); duy = -(mus**2*e).sum()
        # pressure: pi' = -i om u_x + u_x'' - k^2 u_x, per mode (mu != 0)
        uxm = ik*e
        pi = ((-1j*om*uxm + mus**2*uxm - k**2*uxm)/mus).sum()
        return ux, uy, duy, pi
    return f

u0 = stokes(1.0, 0.0)
# first-order slip data: u1y = (1/alpha) d_n u0y, d_n = +d_x at x=0, -d_x at x=1
u1 = stokes(u0(0.0)[2]/alpha, -u0(1.0)[2]/alpha)
# T1: i om T1 - (T1'' - k^2 T1) = 2/(d+2) i om pi0 ; particular T_p = 2/(d+2) pi0 (pi0 harmonic)
Tp = lambda x: 2/(d+2)*u0(x)[3]
T10, T11 = -zs*ik*1.0, 0.0
B = np.array([[1, 1], [np.exp(lam), np.exp(-lam)]])
cT = np.linalg.solve(B, np.array([T10 - Tp(0.0), T11 - Tp(1.0)]))
T1 = lambda x: Tp(x) + cT[0]*np.exp(lam*x) + cT[1]*np.exp(-lam*x)

# sanity: residual of the T1 equation and of the pressure (y-momentum) by finite differences
h = 1e-4; x = 0.37
fT = lambda x: T1(x)
resT = 1j*om*fT(x) - ((fT(x+h)-2*fT(x)+fT(x-h))/h**2 - k**2*fT(x)) - 2/(d+2)*1j*om*u0(x)[3]
uy = lambda x: u0(x)[1]
resy = 1j*om*uy(x) - ((uy(x+h)-2*uy(x)+uy(x-h))/h**2 - k**2*uy(x)) + ik*u0(x)[3]
print(f"sanity residuals: T1 eq {abs(resT):.1e}, y-momentum {abs(resy):.1e}")

xs = list(np.linspace(0, 1, 41))
print(" eps      |U-U0|_uy   |U-U0-eps U1|_uy   ratio   |T-eps T1|   ratio")
prev = None
for eps in (0.04, 0.02, 0.01, 0.005, 0.0025):
    ex, res, _ = relax_new_t(eps, k, om, alpha, beta, 1-Kc, 4/(d+2)-zs, uw=(1, 0), xs=xs)
    e0 = max(abs(ex[x]['uy'] - u0(x)[1]) for x in xs)
    e1 = max(abs(ex[x]['uy'] - u0(x)[1] - eps*u1(x)[1]) for x in xs)
    eT = max(abs(ex[x]['T'] - eps*T1(x)) for x in xs)
    r1 = '' if prev is None else f"{prev[0]/e1:6.2f}"; r2 = '' if prev is None else f"{prev[1]/eT:6.2f}"
    print(f" {eps:7.4f}  {e0:.3e}   {e1:.3e}  {r1:>6}  {eT:.3e}  {r2:>6}")
    prev = (e1, eT)
