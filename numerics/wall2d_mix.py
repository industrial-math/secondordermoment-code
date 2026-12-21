"""Point 4 of the NSF comparison: how the error ratio NSF / cal in the 2D channel depends on the mix of velocity
and temperature data.  Wall data cos(th) * (case U) + sin(th) * (case T) of wall2d_split.py; errors predicted by
superposing the error fields of the split runs (linear in the data; base = U + T is th = 45 deg, flip = -U + T is
th = 135 deg; the superposition error is checked against the direct runs base (wall2d_split_base) and flip
(wall2d_scan_flip)).  Max error over x in [0.25, 0.75], all y.
Usage: python3 wall2d_mix.py  ->  wall2d_mix.txt"""
import numpy as np, json, os
log = []
def p(s): print(s); log.append(s)
M = (('relax', 'cal'), ('nsf', 'NSF'), ('nsf_data', 'NSF-data'))
for eps in (0.01, 0.005):
    d = {c: json.load(open(f'wall2d_split_{c}_{eps}.json')) for c in ('U', 'T')}
    e = {c: {m: {q: np.array(d[c][m][q]) - np.array(d[c]['kin'][q]) for q in ('ux', 'uy', 'T', 'rho')} for m, _ in M} for c in d}
    h = max(d[c]['kin_h'][q] for c in d for q in ('T', 'rho'))
    p(f'eps {eps}: superposed errors (reference uncertainty of the split runs up to {h:.1e} in T, rho)')
    p('   theta |   u: cal    NSF     NSF-d |   T: cal    NSF     NSF-d |  rho: cal   NSF     NSF-d | NSF/cal T, rho | NSF-d/cal T, rho')
    for th in range(0, 180, 15):
        c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
        E = {m: {q: np.abs(c * e['U'][m][q] + s * e['T'][m][q]).max() for q in ('ux', 'T', 'rho')} for m, _ in M}
        p(f'   {th:4d}  | ' + ' | '.join(' '.join(f'{E[m][q]:.1e}' for m, _ in M) for q in ('ux', 'T', 'rho'))
          + f' | {E["nsf"]["T"] / E["relax"]["T"]:5.1f} {E["nsf"]["rho"] / E["relax"]["rho"]:5.1f}   | {E["nsf_data"]["T"] / E["relax"]["T"]:5.1f} {E["nsf_data"]["rho"] / E["relax"]["rho"]:5.1f}')
    for case, sg in (('base', 1), ('flip', -1)):
        fn = f'wall2d_split_{case}_{eps}.json' if case == 'base' else f'wall2d_scan_{case}_{eps}.json'
        if not os.path.exists(fn): continue
        D = json.load(open(fn))
        if 'kin' not in D: continue
        line = f'   direct run {case} (theta = {45 if sg > 0 else 135} deg, amplitude sqrt 2): '
        for m, lab in M:
            dir_ = {q: np.abs(np.array(D[m][q]) - np.array(D['kin'][q])).max() for q in ('ux', 'T', 'rho')}
            sup = {q: np.abs(sg * e['U'][m][q] + e['T'][m][q]).max() for q in ('ux', 'T', 'rho')}
            line += f'{lab}: ' + ' '.join(f'{q} {dir_[q]:.1e} (sup. {sup[q]:.1e})' for q in ('ux', 'T', 'rho')) + ' | '
        p(line + f'ref. unc. T {D["kin_h"]["T"]:.1e} rho {D["kin_h"]["rho"]:.1e}')
open('wall2d_mix.txt', 'w').write('\n'.join(log) + '\n')
