"""Evaluate wall2d_layer_{CASE}_{EPS}.npz (left wall x = 0):
(1) x-profile of the error BGK - cal in Th_xy, Gam_x near the wall,
(2) BGK bulk extrapolated to the wall (polynomial fit on [XA*eps, 0.45]) vs cal at the wall,
(3) layer jump predicted by the exact conservation laws of BGK (moments of g as in nlwall2d, p = rho + T):
    d_x Th_xy = -d_y(p - Th_xx),  d_x (Gam_x + 4 u_x) = -d_y(Gam_y + 4 u_y),  d_x u_x = -d_y u_y
    => jump(Th_xy) = int_0^inf d_y (p - Th_xx)^layer dx,  jump(Gam_x) = int_0^inf d_y Gam_y^layer dx.
Bulk extension: d = BGK - cal (cal: Richardson N = 64, 128) is smooth outside the layer; fit d on [XA*eps, XB]
by a polynomial of degree DEG and extend it to the wall; layer part = d - extension.
Usage: python3 wall2d_layer_eval.py  ->  wall2d_layer.txt"""
import numpy as np, os, sys
from scipy.interpolate import interp1d
XA, XB, DEG = 10, 0.45, 3
ky = 2 * np.pi * np.fft.fftfreq(12, 1 / 12)
Dy = lambda f: np.fft.ifft(1j * ky * np.fft.fft(f, axis=-1), axis=-1).real
log = []
def p(s): print(s); log.append(s)
def cal(R, N, q, x):
    xg = R[f'cal{N}_xf'] if q in ('Txy', 'Gx', 'ux') else R[f'cal{N}_xc']
    return interp1d(xg, R[f'cal{N}_{q}'], axis=0, kind='cubic', fill_value='extrapolate')(x)
def calR(R, q, x): return (4 * cal(R, 128, q, x) - cal(R, 64, q, x)) / 3
for case in ('U', 'T', 'base'):
    for eps in (0.02, 0.01, 0.005):
        f = f'wall2d_layer_{case}_{eps}.npz'
        if not os.path.exists(f): continue
        R = dict(np.load(f)); x = R['kin_x']; K = {q: R['kin_' + q] for q in ('rho', 'ux', 'uy', 'T', 'Txx', 'Txy', 'Gx', 'Gy')}
        K['p'] = K['rho'] + K['T']
        C = {q: calR(R, q, x) for q in ('rho', 'ux', 'uy', 'T', 'Txx', 'Txy', 'Gx', 'Gy')}; C['p'] = C['rho'] + C['T']
        m = (x >= XA * eps) & (x <= XB)
        dext = {q: np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyfit(x[m], (K[q] - C[q])[m], DEG)).T for q in K}
        ext = {q: C[q] + dext[q] for q in K}
        L = {q: K[q] - ext[q] for q in K}
        w0 = x <= XA * eps
        integ = lambda g: np.trapezoid(g[w0], x[w0], axis=0)
        jTxy = integ(Dy(L['p'] - L['Txx'])); jGx = integ(Dy(L['Gy']))
        p(f'case {case} eps {eps}  (BGK res {float(R["kin_res"]):.1e}, n = {len(x)})')
        for q, jp in (('Txy', jTxy), ('Gx', jGx)):
            sc = np.abs(K[q][0]).max(); c0 = C[q][0]
            e_wall = np.abs(c0 - K[q][0]).max(); e_ext = np.abs(c0 - ext[q][0]).max()
            jump = K[q][0] - ext[q][0]
            p(f'  {q}: max|BGK wall| {sc:.3e} | cal - BGK at wall {e_wall:.2e} ({e_wall/sc:.1e} rel) | cal - BGK bulk extrapolated {e_ext:.2e} ({e_ext/sc:.1e} rel)'
              f' | layer jump {np.abs(jump).max():.2e}, from conservation {np.abs(jp).max():.2e}, mismatch {np.abs(jump - jp).max():.1e}')
            prof = []
            for k in (0, 0.5, 1, 2, 4, 8, 16):
                xx = k * eps; Kq = interp1d(x, K[q], axis=0, kind='cubic')(xx); prof.append(np.abs(calR(R, q, xx) - Kq).max())
            xx = 0.25; Kq = interp1d(x, K[q], axis=0, kind='cubic')(xx); pb = np.abs(calR(R, q, xx) - Kq).max()
            p('     |cal - BGK| at x/eps = 0, .5, 1, 2, 4, 8, 16: ' + ' '.join(f'{v:.1e}' for v in prof) + f' | at x = 0.25: {pb:.1e}')
        p(f'  layer parts at the wall: max|Txx^L| {np.abs(L["Txx"][0]).max():.2e}, |p^L| {np.abs(L["p"][0]).max():.2e}, |Gy^L| {np.abs(L["Gy"][0]).max():.2e}, |uy^L| {np.abs(L["uy"][0]).max():.2e}; bulk u_x extrapolated to wall {np.abs(ext["ux"][0]).max():.2e}')
open('wall2d_layer.txt', 'w').write('\n'.join(log) + '\n')
