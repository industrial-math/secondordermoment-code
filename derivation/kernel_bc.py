"""ker A_nu of the coupled system and the Grad-form wall functionals (nu = e_1), d = 2, 3:
check B R_0 = 0 and ker A_nu cap ker S = {0}."""
import sympy as sp
exec(open('coupled3d.py').read().split("lam=sp.Symbol")[0])
al, be = sp.symbols('alpha beta')
for d in (2, 3):
    U, A, A0, xi, n = build(d, True)
    Ae1 = A.subs({xi[0]: 1, **{x: 0 for x in xi[1:]}})
    K = Ae1.nullspace(); idx = {str(s): i for i, s in enumerate(U)}
    ok = True; nondeg = True
    for v in K:
        val = lambda s: v[idx[s]]
        th11 = val('th11')
        funcs = [val('u1')] + [val('th1%d' % (j + 1)) - al * (val('u%d' % (j + 1)) + val('g%d' % (j + 1)) / (d + 2)) for j in range(1, d)] \
                + [val('g1') - be * (val('T') + 2 * th11 / (d + 2))]
        ok &= all(sp.simplify(f) == 0 for f in funcs)
    # ker A cap ker S: kernel vectors with all W-components zero
    W = [i for i, s in enumerate(U) if str(s).startswith(('th', 'g'))]
    Km = sp.Matrix.hstack(*K); sub = Km.extract(W, list(range(Km.shape[1])))
    print(f"d={d}: dim ker A_nu = {len(K)} (n_v - 2(d+1) = {n - 2*(d+1)}), B R0 = 0: {ok}, ker A cap ker S = 0: {sub.rank() == Km.shape[1]}")
