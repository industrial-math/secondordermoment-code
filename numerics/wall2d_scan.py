"""Robustness of the 2D-channel comparison (cal vs NSF with kinetic slip) under changes of the wall data.
Same solvers, grids, sampling and Richardson extrapolation as wall2d_split.py; new wall data:
  flip : u_w = -sin(2 pi y), T_w = cos(2 pi y) at x = 0; u_w = 0, T_w = 1 at x = 1 (base with the velocity data reversed;
         equivalently, by the shift y -> y + 1/2, the temperature variation reversed)
  k2   : base with wavenumber 2: u_w = sin(4 pi y), T_w = cos(4 pi y) at x = 0; u_w = 0, T_w = 1 at x = 1
Usage: python3 wall2d_scan.py CASE EPS  ->  wall2d_scan_{CASE}_{EPS}.json (same layout as wall2d_split_*.json)"""
import numpy as np, json, sys, time
import wall2d_split as W
from relax2d_wall import run

A_, s_ = 1.0, 2 * np.pi
CASES = {'flip': dict(uw0=lambda y: -A_ * np.sin(s_ * y), Tw0=lambda y: A_ * np.cos(s_ * y),
                      uw1=lambda y: 0 * y, Tw1=lambda y: A_ + 0 * y),
         'k2': dict(uw0=lambda y: A_ * np.sin(2 * s_ * y), Tw0=lambda y: A_ * np.cos(2 * s_ * y),
                    uw1=lambda y: 0 * y, Tw1=lambda y: A_ + 0 * y)}

if __name__ == '__main__':
    case, eps = sys.argv[1], float(sys.argv[2]); walls = CASES[case]; FQ, WQ = W.FQ, W.WQ
    res = {'case': case, 'eps': eps}; fn = f'wall2d_scan_{case}_{eps}.json'
    t = time.time(); R = [W.relax_fluxes(eps, walls, N) for N in (64, 128)]
    res['relax'] = {q: v.tolist() for q, v in W.rich(*R).items()}
    res['relax_h'] = {q: float(np.abs(np.asarray(R[1][q]) - np.asarray(R[0][q])).max() / 3) for q in FQ + WQ}
    print(case, eps, f'relax done {time.time()-t:.0f}s', flush=True)
    for name, kw in (('nsf', dict(lam='local', smode='dnun')), ('nsf_data', dict(lam='local', smode='data'))):
        t = time.time(); S = [W.nsf_fluxes(eps, walls, N, **kw) for N in (128, 256)]
        res[name] = {q: v.tolist() for q, v in W.rich(*S).items()}
        res[name + '_h'] = {q: float(np.abs(np.asarray(S[1][q]) - np.asarray(S[0][q])).max() / 3) for q in FQ + WQ}
        print(case, eps, f'{name} done {time.time()-t:.0f}s', flush=True)
    json.dump(res, open(fn, 'w'))
    rr = run(eps, walls, N=64, Ny=12, tend=4.0); K = []
    for lev in (0, 1):
        o = W.kinetic_fluxes(eps, walls, rr, lev, batch=32)
        print(case, eps, 'BGK level', lev, o['info'], flush=True); K.append(o)
        res['kinL%d' % lev] = {q: np.asarray(o[q]).tolist() for q in FQ + WQ}; res['kinL%d_info' % lev] = o['info']
        json.dump(res, open(fn, 'w'))
    res['kin'] = {q: v.tolist() for q, v in W.rich(*K).items()}
    res['kin_h'] = {q: float(np.abs(np.asarray(K[1][q]) - np.asarray(K[0][q])).max() / 3) for q in FQ + WQ}
    json.dump(res, open(fn, 'w')); print(case, eps, 'done', flush=True)
