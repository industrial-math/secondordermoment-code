"""Knudsen-layer diagnosis of the pointwise wall fluxes in the 2D channel (cases of wall2d_split.py).
Saves full x-profiles (graded BGK grid, level LEV) of the BGK moments and the calibrated (cal) solution (N = 64, 128).
Usage: python3 wall2d_layer.py CASE EPS [LEV]  ->  wall2d_layer_{CASE}_{EPS}.npz
"""
import numpy as np, sys, time
from relax2d_wall import run
from kin2d_run import guess_from
from nlwall2d import BGK2D, build_J0, solve_nk3
from wall2d_split import CASES

case, eps = sys.argv[1], float(sys.argv[2]); lev = int(sys.argv[3]) if len(sys.argv) > 3 else 0
walls = CASES[case]; out = {}
for N in (64, 128):
    r = run(eps, walls, N=N, Ny=12, tend=4.0)
    rho, T, uy, a, gy, ux, b, gx = r['state']
    out.update({f'cal{N}_xc': r['xc'], f'cal{N}_xf': r['xf'], f'cal{N}_Txx': a, f'cal{N}_Gy': gy, f'cal{N}_Txy': b,
                f'cal{N}_Gx': gx, f'cal{N}_ux': ux, f'cal{N}_uy': uy, f'cal{N}_T': T, f'cal{N}_rho': rho})
    if N == 64: rr = r
print(case, eps, 'cal done', flush=True)
t = time.time(); grid = (1.2, 0.01, lev); Ny = 12
B0, M, tb = build_J0(eps, grid, Ny, 12, 12, batch=32)
B = BGK2D(eps, walls, grid=grid, Ny=Ny, nh=12, ny=12)
r = solve_nk3(B, M, tb, B.guess(guess_from(rr)), maxit=8, tol=1e-9, verbose=False)
B.F(r['Z'][None]); gp, gn = (g[0] for g in B.last)
vx, vy, w = B.vx, B.vy, B.w; v2 = vx**2 + vy**2
out.update(kin_x=r['x'], kin_rho=r['rho'], kin_ux=r['ux'], kin_uy=r['uy'], kin_T=r['T'],
           kin_Txx=(gp + gn) @ (w * (vx**2 - vy**2) / 2), kin_Txy=(gp - gn) @ (w * vx * vy),
           kin_Gx=(gp - gn) @ (w * vx * (v2 - 4)), kin_Gy=(gp + gn) @ (w * vy * (v2 - 4)),
           kin_res=B.res, kin_time=time.time() - t)
np.savez(f'wall2d_layer_{case}_{eps}.npz', **out)
print(case, eps, 'BGK done', B.res, time.time() - t, flush=True)
