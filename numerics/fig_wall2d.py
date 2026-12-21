"""Figure wall2d.pdf from wall2d_errors2.json and nsf2d.json: errors of all variants in u, T, rho, with reference uncertainty."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = json.load(open('wall2d_errors2.json'))
NS = json.load(open('nsf2d.json'))
for r in R: r['nsf'] = NS[str(r['eps'])]['local']
eps = np.array([r['eps'] for r in R])
V = [('full', 'calibrated', '#1b6ca8', 'o', '-'), ('nsf', 'NSF + kinetic slip', '#c0392b', 'P', '-'), ('lin', 'linear data', '#d9822b', 's', '--'),
     ('old', 'original system, calibrated', '#7b4ea3', '^', '-.'),
     ('unc', 'uncalibrated', '#8c564b', 'D', (0, (5, 1, 1, 1)))]
fig, ax = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
for a, (q, lab) in zip(ax, (('u', '$u$'), ('T', '$T$'), ('rho', r'$\rho$'))):
    for v, name, c, m, ls in V:
        a.loglog(eps, [r[v][q] for r in R], ls=ls, marker=m, color=c, ms=5, lw=1.4, label=name)
    un = [max(r['refunc']['ux'], r['refunc']['uy']) if q == 'u' else r['refunc'][q] for r in R]
    a.loglog(eps, un, color='0.6', ls='--', lw=1, label='reference uncertainty')
    e0 = eps.max(); y0 = 3e-1 if q == 'u' else 1e-1
    a.loglog(eps, y0 * (eps / e0), color='k', lw=0.6); a.loglog(eps, 0.4 * y0 * (eps / e0) ** 2, color='k', lw=0.6)
    a.text(e0 * 1.08, y0, r'$\varepsilon$', fontsize=8); a.text(e0 * 1.08, 0.4 * y0, r'$\varepsilon^2$', fontsize=8)
    a.set_xticks([0.005, 0.01, 0.02, 0.05]); a.set_xticklabels(['0.005', '0.01', '0.02', '0.05']); a.minorticks_off(); a.set_xlim(0.0042, 0.07); a.set_title(lab); a.set_xlabel(r'$\varepsilon$'); a.grid(True, which='major', color='0.9', lw=0.5)
ax[0].set_ylabel('max. error'); ax[0].legend(fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig('../wall2d.pdf')
