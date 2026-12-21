"""Evaluate wall2d_split_{case}_{eps}.json: field errors (cal, NSF) for the split wall data, and flux errors.
Usage: python3 wall2d_split_eval.py  ->  wall2d_split.txt, wall2d_split_summary.json"""
import json, os, numpy as np
FQ = ('ux', 'uy', 'T', 'rho'); FL = ('Txx', 'Txy', 'Gx', 'Gy'); WQ = ('Txy0', 'Gx0', 'Txy1', 'Gx1')
MODELS = (('relax', 'cal'), ('nsf', 'NSF'), ('nsf_data', 'NSF, data form'))
out, log = {}, []
def p(s): print(s); log.append(s)
for case in ('base', 'U', 'T'):
    for eps in (0.02, 0.01, 0.005):
        f = f'wall2d_split_{case}_{eps}.json'
        if not os.path.exists(f): continue
        R = json.load(open(f))
        if 'kin' not in R: continue
        K = {q: np.asarray(v) for q, v in R['kin'].items()}; unc = R['kin_h']
        line = {'unc': unc}
        p(f'case {case} eps {eps}: reference uncertainty u {max(unc["ux"], unc["uy"]):.1e} T {unc["T"]:.1e} rho {unc["rho"]:.1e}'
          + '  fluxes ' + ' '.join(f'{q}:{unc[q]/np.abs(K[q]).max():.1e}' for q in FL)
          + '  walls ' + ' '.join(f'{q}:{unc[q]/np.abs(K[q]).max():.1e}' for q in WQ))
        for key, name in MODELS:
            M = {q: np.asarray(v) for q, v in R[key].items()}
            e = {q: float(np.abs(M[q] - K[q]).max()) for q in FQ}
            rel = {q: float(np.abs(M[q] - K[q]).max() / np.abs(K[q]).max()) for q in FL + WQ}
            mean = {q: (float(np.mean(M[q])), float(np.mean(K[q]))) for q in WQ}
            line[key] = dict(u=max(e['ux'], e['uy']), T=e['T'], rho=e['rho'], rel=rel, mean=mean)
            p(f'   {name:15s} u {line[key]["u"]:.2e} T {e["T"]:.2e} rho {e["rho"]:.2e} | bulk flux rel. err '
              + ' '.join(f'{q}:{rel[q]:.1e}' for q in FL) + ' | wall rel. err ' + ' '.join(f'{q}:{rel[q]:.1e}' for q in WQ))
        p('   y-means at the walls (model, BGK): ' + ' '.join(f'{q}: ' + ' '.join(f'{line[k]["mean"][q][0]:+.4e}' for k, _ in MODELS) + f' / {line["relax"]["mean"][q][1]:+.4e}' for q in WQ))
        p('   max|BGK|: ' + ' '.join(f'{q}:{np.abs(K[q]).max():.3e}' for q in FL + WQ))
        out[f'{case}_{eps}'] = line
json.dump(out, open('wall2d_split_summary.json', 'w'), indent=1)
open('wall2d_split.txt', 'w').write('\n'.join(log) + '\n')
