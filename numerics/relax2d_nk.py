"""Steady relaxation system (eq:model, calibrated, d = 2) in the 2D channel by Newton-Krylov instead of the
pseudo-time march of relax2d_wall.py.  Same discretization: the residual is F(U) = (S_dt(U) - U)/dt, where S_dt is
one step of the AP IMEX scheme of relax2d_wall.py; its zeros are the discrete steady states (independent of dt),
and the IMEX step acts as a preconditioner.  dt = cfl h^2 with cfl = 2 (eight times the marching step; the map
need not be stable for Newton).  Two modes the steady equations leave free are fixed as in the march (zero mean
of rho, zero y-Nyquist component of rho).  Solver: scipy newton_krylov (LGMRES), tolerance f_tol on max|F|.
solve(eps, walls, N) returns the same state tuple as relax2d_wall.run."""
import numpy as np, time
from scipy.optimize import newton_krylov
from relax2d_wall import run

def solve(eps, walls, N=64, Ny=12, cfl=2.0, f_tol=1e-9, z0=None, **kw):
    h = 1.0 / N; dt = cfl * h * h
    shapes = [(N, Ny)] * 5 + [(N + 1, Ny)] * 3
    nyq = np.tile((-1.0) ** np.arange(Ny), N)
    def unpack(z):
        out, o = [], 0
        for s in shapes:
            n = s[0] * s[1]; out.append(z[o:o + n].reshape(s)); o += n
        return out
    pack = lambda U: np.concatenate([u.ravel() for u in U])
    nf = [0]
    def F(z):
        nf[0] += 1; U = unpack(z)
        r = run(eps, walls, N=N, Ny=Ny, tend=0.5 * dt, cfl=cfl, U0=U, **kw)
        Fz = (pack(r['state']) - z) / dt
        Fz[:N * Ny] += U[0].mean() + (U[0].ravel() * nyq).mean() * nyq
        return Fz
    t = time.time()
    z = newton_krylov(F, np.zeros(sum(a * b for a, b in shapes)) if z0 is None else z0,
                      method='lgmres', f_tol=f_tol, inner_maxiter=200)
    return dict(state=tuple(unpack(z)), xc=(np.arange(N) + 0.5) * h, xf=np.linspace(0, 1, N + 1),
                nfev=nf[0], time=time.time() - t, res=float(np.abs(F(z)).max()))
