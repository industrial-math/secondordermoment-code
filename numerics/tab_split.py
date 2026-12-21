"""LaTeX rows of the tables tab:split and tab:wallflux from wall2d_split_summary.json (run wall2d_split_eval.py first)."""
import json
S = json.load(open('wall2d_split_summary.json'))
def f(x):
    m, e = f'{x:.1e}'.split('e'); e = int(e)
    return f'${m}\\cdot10^{{{e}}}$' if e else f'${m}$'
def pc(x): return '$' + f'{100*x:.2g}' + '$'
print('% tab:split')
for case in ('U', 'T'):
    print(f'% case {case}')
    for eps in (0.02, 0.01, 0.005):
        k = f'{case}_{eps}'
        if k not in S: continue
        L = S[k]; r = [L['relax'][q] for q in ('u', 'T', 'rho')] + [L['nsf'][q] for q in ('u', 'T', 'rho')] + [L['nsf_data'][q] for q in ('T', 'rho')]
        print(f'{eps} & ' + ' & '.join(f(x) for x in r) + r'\\')
print('% tab:wallflux  (relative errors in percent)')
for case in ('base', 'U', 'T'):
    for eps in (0.02, 0.01, 0.005):
        k = f'{case}_{eps}'
        if k not in S: continue
        L = S[k]; row = []
        for key in ('relax', 'nsf'):
            rel = L[key]['rel']
            row += [max(rel['Txx'], rel['Txy']), max(rel['Gx'], rel['Gy'])]
        for key in ('relax', 'nsf'):
            rel = L[key]['rel']
            row += [rel['Txy0'], rel['Gx0']]
        print(f'{case} & {eps} & ' + ' & '.join(pc(x) for x in row) + r'\\')
