"""LaTeX rows of Table tab:wall2d and observed orders from wall2d_errors2.json and nsf2d.json (NSF + kinetic slip)."""
import json, numpy as np
R = sorted(json.load(open('wall2d_errors2.json')), key=lambda r: -r['eps'])
NS = json.load(open('nsf2d.json'))
for r in R: r['nsf'] = NS[str(r['eps'])]['local']
f = lambda x: '$%.1f\\cdot10^{%d}$' % (x / 10 ** np.floor(np.log10(x)), np.floor(np.log10(x)))
cols = [('full', 'u'), ('full', 'T'), ('full', 'rho'), ('nsf', 'u'), ('nsf', 'T'), ('nsf', 'rho')] + [(v, q) for v in ('lin', 'old', 'oldnl', 'unc') for q in ('T', 'rho')]
for r in R:
    print('%g & ' % r['eps'] + ' & '.join(f(r[v][q]) for v, q in cols) + '\\\\')
print('% observed orders between successive eps')
for i in range(1, len(R)):
    a, b = R[i - 1], R[i]; L = np.log(a['eps'] / b['eps'])
    print('%g->%g: ' % (a['eps'], b['eps']) + '  '.join('%s/%s %.2f' % (v, q, np.log(a[v][q] / b[v][q]) / L) for v in ('full', 'nsf', 'lin', 'old', 'oldnl', 'unc') for q in ('u', 'T', 'rho')))
for r in R:
    print(r['eps'], 'refunc', {q: '%.1e' % x for q, x in r['refunc'].items()}, 'ratio', r['ratio'])
