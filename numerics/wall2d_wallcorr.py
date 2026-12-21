"""Second-order wall fluxes of the calibrated system by adding the Knudsen-layer jump of BGK (kinlib/layerflux.py):
    Th_xy^corr = Th_xy^cal + eps^2 d_y [A_T d_x T + A_s d_x u_x],
    Gam_x^corr = Gam_x^cal + eps^2 d_y [B_u d_x u_y + B_K d_y T_w]          (wall x = 0, chi = 1, d = 2),
with the normal derivatives of the cal solution at the wall.  Compared with BGK at the wall, relative to max|BGK|,
for the cases of wall2d_layer.py (files wall2d_layer_{CASE}_{EPS}.npz), against its level-0 BGK solution and, where
wall2d_split_{CASE}_{EPS}.json exists, against the two-level reference of wall2d_split.py (cal values from there).
Usage: python3 wall2d_wallcorr.py  ->  wall2d_wallcorr.txt"""
import numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from layerflux import coefficients
from scipy.interpolate import interp1d
from wall2d_split import CASES

C = coefficients(1.0)
ky = 2 * np.pi * np.fft.fftfreq(12, 1 / 12)
Dy = lambda f: np.fft.ifft(1j * ky * np.fft.fft(f, axis=-1), axis=-1).real
log = []
def p(s): print(s); log.append(s)
p('layer coefficients (chi = 1, d = 2): ' + ', '.join(f'{k} = {v:.6f}' for k, v in C.items()))

def cal(R, N, q, x):
    xg = R[f'cal{N}_xf'] if q in ('Txy', 'Gx', 'ux') else R[f'cal{N}_xc']
    return interp1d(xg, R[f'cal{N}_{q}'], axis=0, kind='cubic', fill_value='extrapolate')(x)
def calR(R, q, x): return (4 * cal(R, 128, q, x) - cal(R, 64, q, x)) / 3
def dx0(R, q, eps):
    """d/dx at x = 0 of the cal field: quadratic fit on [0, 0.06] (cal has no layer)."""
    xs = np.linspace(0, 0.06, 13); f = calR(R, q, xs)
    return np.polynomial.polynomial.polyfit(xs, f, 3)[1]

for case in ('U', 'T', 'base'):
    for eps in (0.02, 0.01, 0.005):
        fn = f'wall2d_layer_{case}_{eps}.npz'
        if not os.path.exists(fn): continue
        R = dict(np.load(fn)); y = np.arange(12) / 12
        Txy_c, Gx_c = calR(R, 'Txy', 0.0), calR(R, 'Gx', 0.0)
        Txy_k, Gx_k = R['kin_Txy'][0], R['kin_Gx'][0]
        Tx, uxx, uyx = dx0(R, 'T', eps), dx0(R, 'ux', eps), dx0(R, 'uy', eps)
        Twall = CASES[case]['Tw0'](y)          # wall temperature data at x = 0
        jT = eps**2 * Dy(C['A_T'] * Tx + C['A_s'] * uxx)
        jG = eps**2 * Dy(C['B_u'] * uyx + C['B_K'] * Dy(Twall))
        p(f'case {case} eps {eps}')
        S = None
        if os.path.exists(f'wall2d_split_{case}_{eps}.json'):
            import json; S = json.load(open(f'wall2d_split_{case}_{eps}.json'))
        for q, ck, cc, j in (('Txy', Txy_k, Txy_c, jT), ('Gx', Gx_k, Gx_c, jG)):
            sc = np.abs(ck).max()
            e0 = np.abs(cc - ck).max() / sc; e1 = np.abs(cc + j - ck).max() / sc
            o = ''
            if S is not None:   # against the two-level reference of wall2d_split.py (as in the flux table)
                kk = np.array(S['kin'][q + '0']); rr = np.array(S['relax'][q + '0']); sk = np.abs(kk).max()
                o = f' | two-level reference: cal {np.abs(rr - kk).max() / sk:.2e}, cal + jump {np.abs(rr + j - kk).max() / sk:.2e} rel'
            p(f'  {q}: max|BGK wall| {sc:.3e} | cal {e0:.2e} rel | cal + layer jump {e1:.2e} rel | max predicted jump {np.abs(j).max():.2e}, BGK - cal {np.abs(ck - cc).max():.2e}' + o)
open('wall2d_wallcorr.txt', 'w').write('\n'.join(log) + '\n')
