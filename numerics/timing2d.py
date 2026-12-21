"""Wall-clock times of the steady solvers in the 2D channel (Section 7.4), on one machine:
relaxation system (eq:model, calibrated) with N = 64, 128 cells, and BGK at grid levels 0, 1.
Usage: python3 timing2d.py eps   ->  timing2d_{eps}.json"""
import numpy as np, json, sys, time, os
from relax2d_wall import run
from wall2d_case import WALLS
from kin2d_run import kinetic
eps = float(sys.argv[1]); out = {'eps': eps, 'cores': os.cpu_count()}
for N in (64, 128):
    t = time.time(); rr = run(eps, WALLS, N=N, Ny=12, tend=4.0, model='new', data='full')
    out[f'relax_N{N}'] = time.time() - t; print('relax', N, f"{out[f'relax_N{N}']:.0f}s", flush=True)
    if N == 64: r64 = rr
for lev in (0, 1):
    t = time.time(); o = kinetic(eps, WALLS, r64, grid=(1.2, 0.01, lev), batch=32)
    out[f'bgk_L{lev}'] = time.time() - t; out[f'bgk_L{lev}_n'] = int(o['n'])
    print('bgk level', lev, 'n', o['n'], f"{out[f'bgk_L{lev}']:.0f}s", flush=True)
json.dump(out, open(f'timing2d_{eps}.json', 'w'), indent=1)
