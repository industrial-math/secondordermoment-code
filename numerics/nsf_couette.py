"""Baseline for the Couette table (Section 7.3): compressible Navier-Stokes-Fourier with first-order
kinetic slip/jump conditions, i.e. the standard slip-flow model, for BGK with nu_c = rho_f (d = 2).

Physical variables (rho_f, u_f, T_f), steady planar Couette flow, u_{f,x} = 0, so p_f = rho_f T_f = const.
Chapman-Enskog transport coefficients of the scaled BGK equation (eq:bgk):
    mu = eps T_f,   kappa = eps (d+2)/2 T_f   (Pr = 1).
Momentum: -mu u' = S (const);  energy: -kappa T' + S u = E (const);  mass constraint int (rho_f - 1) = 0.
Wall conditions (eq:kinslip), with the kinetic coefficients of Table 6.1 (chi = 1):
    u_f - eps u_w   = eps zeta_u lam dn u_f,      T_f - (1 + eps T_w) = eps zeta_T lam dn T_f,
with lam = 1 (reference mean free path) or lam = sqrt(T_f)/rho_f (local mean free path at the wall);
the two differ at O(eps^2).  Errors are measured in the scaled variables of (eq:phys) against the cached
BGK references couette_kin_{case}_{eps}.npz of nlwall.py.
Usage: python3 nsf_couette.py [d]   (d = 2 default; d = 3 uses couette3d_kin_* references)
"""
import numpy as np, json, sys
from scipy.integrate import solve_bvp

def nsf_couette(eps, uw, Tw, D=2, zu=1.437112, zT=1.955718, lam='local', xs=None):
    e = eps; kfac = (D + 2) / 2
    def unpack(y, p):
        u, T, m = y; S, E, P = p; rho = P / T
        return u, T, rho
    def rhs(x, y, p):
        u, T, rho = unpack(y, p); S, E, P = p
        mu = e * T; ka = e * kfac * T
        return np.vstack([-S / mu, (S * u - E) / ka, rho - 1])
    def bc(ya, yb, p):
        S, E, P = p; out = []
        for y, sgn, w in ((ya, 1, 0), (yb, -1, 1)):
            u, T, m = y; rho = P / T
            l = 1.0 if lam == 'ref' else np.sqrt(T) / rho
            du = -S / (e * T); dT = (S * u - E) / (e * kfac * T)
            out += [u - e * uw[w] - e * zu * l * sgn * du, T - (1 + e * Tw[w]) - e * zT * l * sgn * dT]
        return np.array(out + [ya[2], yb[2]])
    x = np.linspace(0, 1, 201)
    y0 = np.vstack([e * (uw[0] + (uw[1] - uw[0]) * x), 1 + e * (Tw[0] + (Tw[1] - Tw[0]) * x), 0 * x])
    p0 = np.array([-e * e * (uw[1] - uw[0]), -e * e * kfac * (Tw[1] - Tw[0]), 1 + e * (Tw[0] + Tw[1]) / 2])
    sol = solve_bvp(rhs, bc, x, y0, p=p0, tol=1e-12, max_nodes=400000)
    assert sol.success, sol.message
    u, T, _ = sol.sol(xs); P = sol.p[2]; rf = P / T
    # scaled variables (eq:phys): rho = (rho_f-1)/eps, u = rho_f u_f/eps, T = rho_f (T_f-1)/eps + eps |u|^2/(d rho_f)
    us = rf * u / e
    return dict(uy=us, T=rf * (T - 1) / e + e * us**2 / (D * rf), rho=(rf - 1) / e)

if __name__ == "__main__":
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    zT = 1.955718 if D == 2 else 1.842329
    pre = 'couette_kin' if D == 2 else 'couette3d_kin'
    cases = {'I': ((-1., 1.), (-1., 1.)), 'II': ((-1., 1.), (0., 2.))}
    xs = np.linspace(0.25, 0.75, 11); res = {}
    for c, (uw, Tw) in cases.items():
        res[c] = {}
        print(f"case {c} (d={D}): max error on [0.25,0.75] in u_y, T, rho", flush=True)
        for eps in (0.1, 0.05, 0.02, 0.01, 0.005):
            d = np.load(f'{pre}_{c}_{eps}.npz'); kin = {q: d[q] for q in ('uy', 'T', 'rho')}
            res[c][str(eps)] = {}
            line = f" eps={eps:6.3f} |"
            for lam in ('local', 'ref'):
                r = nsf_couette(eps, uw, Tw, D=D, zT=zT, lam=lam, xs=xs)
                errs = [float(np.max(np.abs(r[q] - kin[q]))) for q in ('uy', 'T', 'rho')]
                res[c][str(eps)]['nsf/' + lam] = errs; line += f" nsf/{lam}: " + " ".join(f"{v:.2e}" for v in errs) + " |"
            print(line, flush=True)
    json.dump(res, open(f'nsf_couette{"" if D == 2 else "3d"}.json', 'w'), indent=1)
