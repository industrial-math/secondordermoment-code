"""Point 3 of the NSF comparison: is the wall stress / wall heat flux (the measurable fluxes) a quantity where the
second-order system beats NSF?  Both models miss the Knudsen-layer jump of the wall fluxes (O(eps^2) absolute).
Here the same jump (kinlib/layerflux.py, eq. layerjump; computed from the cal fields as in wall2d_wallcorr.py)
is added to cal and to NSF with kinetic slip (both variants of the strain-driven jump).  Cal + jump is second
order; NSF + jump keeps the error of the missing Burnett fluxes (thermal stress, strain heat flux) at the wall.
Errors against the two-level BGK reference of wall2d_split.py, relative to max|BGK wall flux|, wall x = 0.
Usage: python3 wall2d_wallcorr_nsf.py  ->  wall2d_wallcorr_nsf.txt"""
import numpy as np, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from layerflux import coefficients
from wall2d_split import CASES
from scipy.interpolate import interp1d
ky = 2 * np.pi * np.fft.fftfreq(12, 1 / 12)
Dy = lambda f: np.fft.ifft(1j * ky * np.fft.fft(f, axis=-1), axis=-1).real
def cal(R, N, q, x):      # as in wall2d_wallcorr.py
    xg = R[f'cal{N}_xf'] if q in ('Txy', 'Gx', 'ux') else R[f'cal{N}_xc']
    return interp1d(xg, R[f'cal{N}_{q}'], axis=0, kind='cubic', fill_value='extrapolate')(x)
def calR(R, q, x): return (4 * cal(R, 128, q, x) - cal(R, 64, q, x)) / 3
def dx0(R, q, eps):
    xs = np.linspace(0, 0.06, 13); f = calR(R, q, xs)
    return np.polynomial.polynomial.polyfit(xs, f, 3)[1]

C = coefficients(1.0); log = []
def p(s): print(s); log.append(s)
p('wall x = 0, relative max error over y against the two-level BGK reference (wall2d_split.py)')
p('columns: without jump (cal, NSF, NSF data form) | with the layer jump added (cal, NSF, NSF data form)')
for case in ('U', 'T', 'base'):
    for eps in (0.02, 0.01, 0.005):
        fn = f'wall2d_layer_{case}_{eps}.npz'; fs = f'wall2d_split_{case}_{eps}.json'
        if not (os.path.exists(fn) and os.path.exists(fs)): continue
        R = dict(np.load(fn)); S = json.load(open(fs)); y = np.arange(12) / 12
        Tx, uxx, uyx = dx0(R, 'T', eps), dx0(R, 'ux', eps), dx0(R, 'uy', eps)
        J = dict(Txy=eps**2 * Dy(C['A_T'] * Tx + C['A_s'] * uxx),
                 Gx=eps**2 * Dy(C['B_u'] * uyx + C['B_K'] * Dy(CASES[case]['Tw0'](y))))
        for q in ('Txy', 'Gx'):
            kk = np.array(S['kin'][q + '0']); sk = np.abs(kk).max()
            e = {m: np.abs(np.array(S[m][q + '0']) - kk).max() / sk for m in ('relax', 'nsf', 'nsf_data')}
            ej = {m: np.abs(np.array(S[m][q + '0']) + J[q] - kk).max() / sk for m in ('relax', 'nsf', 'nsf_data')}
            p(f'{case:4s} eps {eps:5.3f} {q:3s} max|BGK| {sk:.2e} | {e["relax"]:.2e} {e["nsf"]:.2e} {e["nsf_data"]:.2e}'
              f' | +jump {ej["relax"]:.2e} {ej["nsf"]:.2e} {ej["nsf_data"]:.2e}  (ref. unc. {S["kin_h"][q + "0"] / sk:.1e})')
open('wall2d_wallcorr_nsf.txt', 'w').write('\n'.join(log) + '\n')
