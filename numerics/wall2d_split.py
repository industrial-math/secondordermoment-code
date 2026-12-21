"""Two-dimensional channel of Section 7.5: (a) the wall data split into their velocity part and their temperature part,
(b) stresses and heat fluxes, for BGK, the calibrated second-order system and NSF with kinetic slip.

Cases:  base = wall data of wall2d_case.WALLS (u_w = sin, T_w = cos at x = 0; u_w = 0, T_w = 1 at x = 1)
        U    = velocity data only (u_w = sin(2 pi y) at x = 0, T_w = 0 on both walls): slip, strain-driven jump
        T    = temperature data only (u_w = 0, T_w as in base): temperature jump, thermal creep
Fluxes in the scaled moment variables of the paper, Th = <A g>, Gam = 2 <B g>:
  bulk: Th_xx, Th_xy, Gam_x, Gam_y on x in [0.25, 0.75] (11 points), all y;
  walls: Th_xy and Gam_x at x = 0 and x = 1 (all y); their y-means are exact invariants of the steady problem
  (conservation of tangential momentum and of energy), so they do not depend on the Knudsen layer.
BGK: nested grids L0, L1 (Richardson); relaxation: N = 64, 128 (Richardson); NSF: N = 128, 256 (Richardson).
Usage: python3 wall2d_split.py CASE EPS   ->  wall2d_split_{CASE}_{EPS}.json
"""
import numpy as np, json, sys, time
from scipy.interpolate import interp1d
from relax2d_wall import run, at
from wall2d_case import WALLS
from kin2d_run import XS, fourier_resample, guess_from
from nlwall2d import BGK2D, build_J0, solve_nk3
from nsf2d import NSF2D, A_WALL

A_, s_ = 1.0, 2 * np.pi
CASES = {'base': WALLS,
         'U': dict(uw0=lambda y: A_ * np.sin(s_ * y), Tw0=lambda y: 0 * y, uw1=lambda y: 0 * y, Tw1=lambda y: 0 * y),
         'T': dict(uw0=lambda y: 0 * y, Tw0=lambda y: A_ * np.cos(s_ * y), uw1=lambda y: 0 * y, Tw1=lambda y: A_ + 0 * y)}
FQ = ('ux', 'uy', 'T', 'rho', 'Txx', 'Txy', 'Gx', 'Gy')
WQ = ('Txy0', 'Gx0', 'Txy1', 'Gx1')
D = 2


def kinetic_fluxes(eps, walls, rr, lev, Ny=12, nh=12, ny=12, batch=32):
    t = time.time(); grid = (1.2, 0.01, lev)
    B0, M, tb = build_J0(eps, grid, Ny, nh, ny, batch=batch)
    B = BGK2D(eps, walls, grid=grid, Ny=Ny, nh=nh, ny=ny)
    r = solve_nk3(B, M, tb, B.guess(guess_from(rr)), maxit=8, tol=1e-9, verbose=False)
    B.F(r['Z'][None]); gp, gn = (g[0] for g in B.last)            # (n, Ny, nv): v_x > 0 and mirrored v_x < 0
    vx, vy, w = B.vx, B.vy, B.w; v2 = vx**2 + vy**2
    mom = dict(Txx=(gp + gn) @ (w * (vx**2 - vy**2) / 2), Txy=(gp - gn) @ (w * vx * vy),
               Gx=(gp - gn) @ (w * vx * (v2 - 4)), Gy=(gp + gn) @ (w * vy * (v2 - 4)))
    out = {q: fourier_resample(interp1d(r['x'], r[q], axis=0, kind='cubic')(XS), 12) for q in ('rho', 'ux', 'uy', 'T')}
    out.update({q: fourier_resample(interp1d(r['x'], mom[q], axis=0, kind='cubic')(XS), 12) for q in mom})
    out.update(Txy0=mom['Txy'][0], Gx0=mom['Gx'][0], Txy1=mom['Txy'][-1], Gx1=mom['Gx'][-1])
    out['info'] = dict(n=int(B.n), res=float(B.res), lam=float(B.lam), time=time.time() - t)
    return out


def relax_fluxes(eps, walls, N):
    r = run(eps, walls, N=N, Ny=12, tend=4.0)
    rho, T, uy, a, gy, ux, b, gx = r['state']
    xc, xf = r['xc'], r['xf']
    out = {q: at(r, q, XS) for q in ('ux', 'uy', 'T', 'rho')}
    out['Txx'] = interp1d(xc, a, axis=0, kind='cubic')(XS); out['Gy'] = interp1d(xc, gy, axis=0, kind='cubic')(XS)
    out['Txy'] = interp1d(xf, b, axis=0, kind='cubic')(XS); out['Gx'] = interp1d(xf, gx, axis=0, kind='cubic')(XS)
    out.update(Txy0=b[0], Gx0=gx[0], Txy1=b[-1], Gx1=gx[-1])
    out['info'] = dict(change=float(r['change']))
    return out


def nsf_fluxes(eps, walls, N, **kw):
    M = NSF2D(eps, walls=walls, N=N, Ny=12, **kw); Z = M.solve()
    out = M.output(Z, XS); F = M.fields(Z); e, h = M.e, M.h; Dy = M.Dy
    wxf, wy, rho, T, rf, Tf, wyf = (F[k] for k in ('wxf', 'wy', 'rho', 'T', 'rf', 'Tf', 'wyf'))
    th, th0, th1, wy0, wy1 = F['th'], F['th0'], F['th1'], F['wy0'], F['wy1']
    dxf, dxc = F['dxf'], F['dxc']
    xc = (np.arange(N) + 0.5) / N; xf = np.linspace(0, 1, N + 1)
    # centres: Th = eps (A(u)/rho_f - T_f D(w)), Gam = eps (d+2)(u th - T_f grad th) + eps^2 (rho_f |w|^2 w - 2 T_f D(w) w)
    wxc = 0.5 * (wxf[1:] + wxf[:-1]); dwx = np.diff(wxf, axis=0) / h; dwy = dxc(wy, wy0, wy1)
    Dxx = dwx - Dy(wy); Dxy = dwy + Dy(wxc); dthx = dxc(th, th0, th1); dthy = Dy(th)
    ux, uy = rho * wxc, rho * wy; w2 = wxc**2 + wy**2
    Txx = e * ((ux**2 - uy**2) / 2 / rho - T * Dxx); Txy = e * (ux * uy / rho - T * Dxy)
    Gx = e * 4 * (ux * th - T * dthx) + e**2 * (rho * w2 * wxc - 2 * T * (Dxx * wxc + Dxy * wy))
    Gy = e * 4 * (uy * th - T * dthy) + e**2 * (rho * w2 * wy - 2 * T * (Dxy * wxc - Dxx * wy))
    for q, v in (('Txx', Txx), ('Txy', Txy), ('Gx', Gx), ('Gy', Gy)):
        out[q] = interp1d(xc, v, axis=0, kind='cubic')(XS)
    # walls (u_x = 0 there): Th_xy = -eps T_f D_xy(w), Gam_x = -eps (d+2) T_f d_x th - 2 eps^2 T_f D_xy w_y
    dwyf = dxf(wy, wy0, wy1); dthf = dxf(th, th0, th1); Dxyf = dwyf + Dy(wxf)
    for j, tag in ((0, '0'), (-1, '1')):
        out['Txy' + tag] = -e * Tf[j] * Dxyf[j]
        out['Gx' + tag] = -e * 4 * Tf[j] * dthf[j] - 2 * e**2 * Tf[j] * Dxyf[j] * wyf[j]
    out['info'] = dict(res=float(M.res))
    return out


def rich(a, b, ratio=4):
    return {q: (ratio * np.asarray(b[q]) - np.asarray(a[q])) / (ratio - 1) for q in FQ + WQ}


if __name__ == '__main__':
    case, eps = sys.argv[1], float(sys.argv[2]); walls = CASES[case]
    res = {'case': case, 'eps': eps}
    t = time.time(); R = [relax_fluxes(eps, walls, N) for N in (64, 128)]
    res['relax'] = {q: v.tolist() for q, v in rich(*R).items()}
    res['relax_h'] = {q: float(np.abs(np.asarray(R[1][q]) - np.asarray(R[0][q])).max() / 3) for q in FQ + WQ}
    print(case, eps, f'relax done {time.time()-t:.0f}s', flush=True)
    for name, kw in (('nsf', dict(lam='local', smode='dnun')), ('nsf_data', dict(lam='local', smode='data'))):
        t = time.time(); S = [nsf_fluxes(eps, walls, N, **kw) for N in (128, 256)]
        res[name] = {q: v.tolist() for q, v in rich(*S).items()}
        res[name + '_h'] = {q: float(np.abs(np.asarray(S[1][q]) - np.asarray(S[0][q])).max() / 3) for q in FQ + WQ}
        print(case, eps, f'{name} done {time.time()-t:.0f}s', flush=True)
    json.dump(res, open(f'wall2d_split_{case}_{eps}.json', 'w'))
    rr = run(eps, walls, N=64, Ny=12, tend=4.0)
    K = []
    for lev in (0, 1):
        o = kinetic_fluxes(eps, walls, rr, lev, batch=32)
        print(case, eps, 'BGK level', lev, o['info'], flush=True); K.append(o)
        res['kinL%d' % lev] = {q: np.asarray(o[q]).tolist() for q in FQ + WQ}; res['kinL%d_info' % lev] = o['info']
        json.dump(res, open(f'wall2d_split_{case}_{eps}.json', 'w'))
    res['kin'] = {q: v.tolist() for q, v in rich(*K).items()}
    res['kin_h'] = {q: float(np.abs(np.asarray(K[1][q]) - np.asarray(K[0][q])).max() / 3) for q in FQ + WQ}
    json.dump(res, open(f'wall2d_split_{case}_{eps}.json', 'w'))
    print(case, eps, 'done', flush=True)
