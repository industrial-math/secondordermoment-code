"""Errors of the relaxation variants against the 2D kinetic reference built from nested grids L0, L1 (, L2)."""
import json, os, numpy as np
Q = ('ux', 'uy', 'T', 'rho')
def load(eps, lev):
    f = f'wall2d_kinL{lev}_{eps}.json'
    return {q: np.array(v) for q, v in json.load(open(f)).items()} if os.path.exists(f) else None
rows = []
for eps in (0.05, 0.02, 0.01, 0.005):
    L = [load(eps, l) for l in range(3)]; L = [x for x in L if x is not None]
    if len(L) < 2: continue
    ref, unc, ratio = {}, {}, {}
    for q in Q:
        if len(L) == 3:
            d1 = np.abs(L[1][q] - L[0][q]).max(); d2 = np.abs(L[2][q] - L[1][q]).max(); R = d1 / d2; ratio[q] = R
            Rc = min(max(R, 2.0), 8.0)
            r_obs = L[2][q] + (L[2][q] - L[1][q]) / (Rc - 1); r_4 = L[2][q] + (L[2][q] - L[1][q]) / 3
            ref[q] = r_obs; unc[q] = float(max(np.abs(r_obs - r_4).max(), np.abs(r_obs - L[2][q]).max() * 0.5))
        else:
            ref[q] = (4 * L[1][q] - L[0][q]) / 3; unc[q] = float(np.abs(L[1][q] - L[0][q]).max() / 3); ratio[q] = None
    Rx = json.load(open(f'wall2d_relax_{eps}.json'))
    line = {'eps': eps, 'levels': len(L), 'refunc': unc, 'ratio': ratio}
    for v in ('full', 'lin', 'old', 'oldnl', 'unc'):
        if v not in Rx: continue
        e = {q: float(np.abs(np.array(Rx[v][q]) - ref[q]).max()) for q in Q}
        line[v] = dict(u=max(e['ux'], e['uy']), T=e['T'], rho=e['rho'])
    rows.append(line)
    print(f"eps={eps} levels={len(L)} unc " + " ".join(f"{q}:{unc[q]:.1e}" for q in Q) + (" ratios " + " ".join(f"{q}:{ratio[q]:.2f}" for q in Q) if len(L) == 3 else ""))
    for v in ('full', 'lin', 'old', 'oldnl', 'unc'):
        if v in line: print(f"   {v:6s} u {line[v]['u']:.2e}  T {line[v]['T']:.2e}  rho {line[v]['rho']:.2e}")
json.dump(rows, open('wall2d_errors2.json', 'w'), indent=1)
