"""Cost of the steady solvers in the 2D channel (base wall data), all on one core, same machine and load:
relaxation system by Newton-Krylov (relax2d_nk.py) and by the pseudo-time march (relax2d_wall.py, N = 64 only),
NSF with kinetic slip by Newton (nsf2d.py).  Also: difference NK - march (N = 64) and the error of each model
against the two-level BGK reference (wall2d_split_base_{eps}.json, Richardson in N as there).
Usage: python3 timing2d_nk.py EPS  ->  timing2d_nk_{EPS}.txt"""
import numpy as np, sys, time, json
from scipy.interpolate import interp1d
from relax2d_wall import run
from relax2d_nk import solve
from nsf2d import NSF2D
from wall2d_case import WALLS
from kin2d_run import XS
eps = float(sys.argv[1]); log = []
def p(s): print(s, flush=True); log.append(s)
ref = json.load(open(f'wall2d_split_base_{eps}.json'))['kin']
def fields_relax(st, N):
    rho, T, uy, a, gy, ux, b, gx = st; h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; xf = np.linspace(0, 1, N + 1)
    f = lambda xg, v: interp1d(xg, v, axis=0, kind='cubic')(XS)
    return dict(ux=f(xf, ux), uy=f(xc, uy), T=f(xc, T), rho=f(xc, rho))
def err(o): return ' '.join(f'{q} {np.abs(np.asarray(o[q]) - np.asarray(ref[q])).max():.2e}' for q in ('ux', 'uy', 'T', 'rho'))
R, S = {}, {}
for N in (64, 128, 256):
    o = solve(eps, WALLS, N=N); R[N] = fields_relax(o['state'], N)
    p(f'relax NK   N={N:4d}: {o["time"]:7.1f} s  ({o["nfev"]} residual evaluations, max|F| {o["res"]:.1e})')
    if N == 64:
        t = time.time(); m = run(eps, WALLS, N=N, Ny=12, tend=4.0); tm = time.time() - t
        p(f'relax march N={N:4d}: {tm:7.1f} s  (max |NK - march| over the state {max(np.abs(a - b).max() for a, b in zip(m["state"], o["state"])):.1e})')
    t = time.time(); M = NSF2D(eps, walls=WALLS, N=N, Ny=12, lam='local', smode='dnun'); Z = M.solve(); tn = time.time() - t
    S[N] = M.output(Z, XS); p(f'NSF Newton N={N:4d}: {tn:7.1f} s')
for N in (128, 256):
    rr = {q: (4 * R[N][q] - R[N // 2][q]) / 3 for q in R[N]}; ss = {q: (4 * np.asarray(S[N][q]) - np.asarray(S[N // 2][q])) / 3 for q in ('ux', 'uy', 'T', 'rho')}
    p(f'errors vs BGK, Richardson N={N // 2},{N}:  cal {err(rr)} | NSF {err(ss)}')
open(f'timing2d_nk_{eps}.txt', 'w').write('\n'.join(log) + '\n')
