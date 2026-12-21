"""Symbolic check of Proposition (Relation to NSF) for d = 2 and d = 3: the second-order Chapman-Enskog fluxes
of BGK (proof of Prop. olddiscrepancy) minus those of compressible NSF (mu = eps T_f, kappa = (d+2)/2 eps T_f),
written in the scaled moments, are D(grad T0) (stress) and 2 Lap u0 (heat flux), and the first-order fluxes agree.
u0 is divergence-free (stream function for d = 2, vector potential for d = 3). Prints zero matrices if true.
Same construction as nsf_vs_bgk.py (d = 2), with the dimension as a parameter."""
import sys
import sympy as sp

def check(d):
    X = sp.symbols('x0:%d' % d); c, e = sp.symbols('c e')
    F = lambda n: sp.Function(n)(*X)
    T0, T1 = F('T0'), F('T1')
    u1 = sp.Matrix([F('a%d' % i) for i in range(d)])
    if d == 2:
        psi = F('psi'); u0 = sp.Matrix([sp.diff(psi, X[1]), -sp.diff(psi, X[0])])
    else:
        A = [F('A%d' % i) for i in range(3)]
        u0 = sp.Matrix([sp.diff(A[2], X[1]) - sp.diff(A[1], X[2]),
                        sp.diff(A[0], X[2]) - sp.diff(A[2], X[0]),
                        sp.diff(A[1], X[0]) - sp.diff(A[0], X[1])])
    I = sp.eye(d)
    grad = lambda f: sp.Matrix([sp.diff(f, v) for v in X])
    Jac = lambda u: sp.Matrix(d, d, lambda i, j: sp.diff(u[i], X[j]))
    def Dm(u):
        J = Jac(u); return J + J.T - sp.Rational(2, d) * J.trace() * I
    Am = lambda u: u * u.T - u.dot(u) / d * I
    div = lambda M: sp.Matrix([sum(sp.diff(M[i, j], X[j]) for j in range(d)) for i in range(d)])
    lap = lambda u: sp.Matrix([sum(sp.diff(u[i], v, 2) for v in X) for i in range(d)])
    r0 = c - T0
    u = u0 + e * u1; T = T0 + e * T1; rf = 1 + e * r0
    uf = e * u / rf; Tf = 1 + e * T / rf - e**2 * u.dot(u) / (d * rf**2)
    Th = e * Am(u) / rf - Tf * Dm(uf)
    q = -e * sp.Rational(d + 2, 2) * Tf * grad(Tf)
    sig = e * Th - e**2 * Am(u) / rf
    Gn = 2 * (q + sp.Rational(d + 2, 2) * e * u * Tf + sig * uf + uf * (rf * uf.dot(uf)) / 2) - e * (d + 2) * u
    co = lambda k: (lambda f: sp.diff(f, e, k).subs(e, 0) / sp.factorial(k))
    th1, th2 = Th.applyfunc(co(1)), Th.applyfunc(co(2))
    g1, g2 = Gn.applyfunc(co(2)), Gn.applyfunc(co(3))
    Th1 = Am(u0) - Dm(u0); G1 = (d + 2) * (u0 * T0 - grad(T0))
    Ap = u0 * u1.T + u1 * u0.T - 2 * u0.dot(u1) / d * I
    th2B = Ap - Dm(u1) - r0 * Th1 - Dm(G1) / (d + 2)
    g2B = ((d + 2) * (u0 * T1 + u1 * T0 - grad(T1)) - sp.Rational(2, d) * u0.dot(u0) * u0 - r0 * G1
           - 2 * div(Th1) - (d + 2) * grad(T0**2))
    res = [sp.simplify(th1 - Th1), sp.simplify(g1 - G1),
           sp.simplify(th2B - th2 - Dm(grad(T0))), sp.simplify(g2B - g2 - 2 * lap(u0))]
    ok = all(m == sp.zeros(*m.shape) for m in res)
    print('d = %d: first order equal: %s, second-order differences D(grad T0), 2 Lap u0: %s'
          % (d, res[0].is_zero_matrix and res[1].is_zero_matrix, ok))
    return ok

if __name__ == '__main__':
    ds = [int(a) for a in sys.argv[1:]] or [2, 3]
    print(all(check(d) for d in ds))
