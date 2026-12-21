"""Linear channel (Section 'Linear channel flows'): the system of Dimarco et al. with calibrated slip/jump conditions
and kinetic creep/strain-jump data, against linearized BGK; and grid refinement of the BGK mode solver.
Writes channel_old.json."""
import numpy as np, sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from channel_unsteady import bgk_channel_t, relax_channel_t
from channel_new import relax_new_t, D
from milne import kramers, jump
from creep import creep
from strainjump import strain_jump
k = np.pi; xs = list(np.linspace(0.25, 0.75, 11)); chi = 1.0
zu, zT, Kc, zs = kramers(chi, 32)[0], jump(chi, D, 32)[0], creep(chi, 32)[0], strain_jump(chi, 32, 2)[0]
a, b = 1 / zu, (D + 2) / zT; out = {}
def errs(rel, kin, case):
    e = []
    for q in (('uy', 'T') if 'uw' in case else ('T', 'uy')):
        ref = np.array([kin[x][q] for x in xs]); val = np.array([rel[x][q] for x in xs]); e.append(float(np.max(np.abs(val - ref)) / np.max(np.abs(ref))))
    return e
for om in (0.0, 2 * np.pi):
    for eps in (0.05, 0.02, 0.01, 0.005, 0.0025):
        line = f"om={om/np.pi:.0f}pi eps={eps:7.4f}"
        for name, case in (('A', dict(uw=(1, 0))), ('B', dict(Tw=(1, 0)))):
            kin, _ = bgk_channel_t(eps, k, om, chi, **case, xs=xs)
            kin2, _ = bgk_channel_t(eps, k, om, chi, **case, xs=xs, nh=24, ny=28)
            old, _, _ = relax_channel_t(eps, k, om, a, b, Kc, zs, **case, xs=xs)
            new, _, _ = relax_new_t(eps, k, om, a, b, 1 - Kc, 4 / (D + 2) - zs, **case, xs=xs)
            eo, en, en2 = errs(old, kin, case), errs(new, kin, case), errs(new, kin2, case)
            ref = max(abs(e2 - e1) / e1 for e1, e2 in zip(en, en2))
            out[f'{om/np.pi:.0f}pi_{eps}_{name}'] = dict(old=eo, new=en, bgk_refine_rel_change=ref)
            line += f" | {name}: old {eo[0]:.1e} {eo[1]:.1e}  new {en[0]:.1e} {en[1]:.1e}  refine {ref:.1e}"
        print(line, flush=True)
json.dump(out, open('channel_old.json', 'w'), indent=1)
