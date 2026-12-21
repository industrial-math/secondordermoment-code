"""Wall shear stress and wall heat flux in nonlinear Couette flow (cases I, II, d = 2, diffuse walls).
In Couette flow the fields depend on x only, so Th_xy and Gam_x are constant and the Knudsen layer causes no jump of
the wall fluxes (cf. kinlib/layerflux.py): the wall fluxes of the calibrated system should agree with BGK to second
order.  BGK: Richardson extrapolation from the grids (1.2, 0.008), (1.1, 0.004) of nlwall.py; the fluxes are evaluated
at x = 1/2 (they are constant up to the discretization error, whose spread over x is printed).
Usage: python3 couette_flux.py  ->  couette_flux.txt"""
import numpy as np
from nlwall import BGKCouette, relax_couette, D
cases = {'I': ((-1., 1.), (-1., 1.)), 'II': ((-1., 1.), (0., 2.))}
zu, zT = 1.437112, 1.955718; al, be = 1 / zu, (D + 2) / zT
log = []
def p(s): print(s, flush=True); log.append(s)
xs = np.linspace(0.25, 0.75, 11)
for c, (uw, Tw) in cases.items():
    prev = None
    for eps in (0.02, 0.01, 0.005):
        F = []
        for g in ((1.2, 0.008), (1.1, 0.004)):
            B = BGKCouette(eps, uw, Tw, grid=g); k = B.solve(maxit=6); B.F(k['Z'][None])
            gp, gn = (q[0] for q in B.last); vx, vy, w = B.vx, B.vy, B.w
            Txy = gp @ (w * vx * vy) - gn @ (w * vx * vy)
            Gx = gp @ (w * vx * (vx**2 + vy**2 - 4)) - gn @ (w * vx * (vx**2 + vy**2 - 4))
            j = np.argmin(abs(B.x - 0.5)); F.append((Txy[j], Gx[j], np.ptp(Txy[len(B.x)//4:-len(B.x)//4]), np.ptp(Gx[len(B.x)//4:-len(B.x)//4])))
        kTxy = (4 * F[1][0] - F[0][0]) / 3; kGx = (4 * F[1][1] - F[0][1]) / 3
        r = relax_couette(eps, uw, Tw, al, be, xs=xs, model='alg', data='full')
        eT, eG = abs(r['Txy'] - kTxy) / abs(kTxy), abs(r['Gx'] - kGx) / abs(kGx)
        o = ''
        if prev: o = f' | order {np.log2(prev[0] / eT):.1f}, {np.log2(prev[1] / eG):.1f}'
        prev = (eT, eG)
        p(f'case {c} eps {eps}: BGK Th_xy {kTxy:.6e} Gam_x {kGx:.6e} (grid change {abs(F[1][0]-F[0][0]):.1e}, {abs(F[1][1]-F[0][1]):.1e};'
          f' spread over x {F[1][2]:.1e}, {F[1][3]:.1e}) | cal {r["Txy"]:.6e} {r["Gx"]:.6e} | rel. error {eT:.2e}, {eG:.2e}{o}')
open('couette_flux.txt', 'w').write('\n'.join(log) + '\n')
