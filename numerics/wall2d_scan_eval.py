"""Evaluate wall2d_scan_{CASE}_{EPS}.json (and the base runs of wall2d_split for comparison): max errors in u_x, u_y,
T, rho on x in [0.25, 0.75] against the two-level BGK reference (or level 0 if level 1 is missing).
Usage: python3 wall2d_scan_eval.py  ->  wall2d_scan.txt"""
import numpy as np, json, os
log = []
def p(s): print(s); log.append(s)
for fn in ('wall2d_split_base_0.01.json', 'wall2d_scan_flip_0.01.json', 'wall2d_scan_k2_0.01.json',
           'wall2d_split_base_0.005.json', 'wall2d_scan_flip_0.005.json'):
    if not os.path.exists(fn): continue
    d = json.load(open(fn)); ref = 'kin' if 'kin' in d else 'kinL0'
    if ref not in d: continue
    unc = ' '.join(f"{q} {d['kin_h'][q]:.1e}" for q in ('ux', 'T', 'rho')) if ref == 'kin' else 'level 0 only'
    p(f"{d['case']} eps {d['eps']} (reference {ref}; uncertainty {unc})")
    E = {}
    for m, lab in (('relax', 'cal'), ('nsf', 'NSF'), ('nsf_data', 'NSF-data')):
        E[m] = {q: np.abs(np.array(d[m][q]) - np.array(d[ref][q])).max() for q in ('ux', 'uy', 'T', 'rho')}
        p(f"   {lab:9s} " + ' '.join(f'{q} {E[m][q]:.2e}' for q in E[m]))
    p(f"   ratio NSF/cal: T {E['nsf']['T'] / E['relax']['T']:.2f} rho {E['nsf']['rho'] / E['relax']['rho']:.2f} | NSF-data/cal: T {E['nsf_data']['T'] / E['relax']['T']:.2f} rho {E['nsf_data']['rho'] / E['relax']['rho']:.2f}")
open('wall2d_scan.txt', 'w').write('\n'.join(log) + '\n')
