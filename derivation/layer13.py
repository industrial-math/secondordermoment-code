import sympy as sp
# d=2, U=(rho,ux,uy,T,a=Th_xx,b=Th_xy,gx,gy); x-direction flux matrix A_x of the rescaled system
lam,c=sp.symbols('lambda c')
iv={k:i for i,k in enumerate(['rho','ux','uy','T','a','b','gx','gy'])}
def Ax(coupling):
    M=sp.zeros(8,8)
    def put(r,cl,v): M[iv[r],iv[cl]]+=v
    put('rho','ux',1)
    for cl in ('a','rho','T'): put('ux',cl,1)
    put('uy','b',1)
    put('T','ux',1); put('T','gx',sp.Rational(1,2))
    put('a','ux',1); put('b','uy',1)
    put('gx','T',4)
    if coupling:   # Hermite coupling: Theta~ eq + 1/(d+2) D(Gamma~), Gamma~ eq + 2 div Theta~
        put('a','gx',sp.Rational(1,4)); put('b','gy',sp.Rational(1,4))
        put('gx','a',2); put('gy','b',2)
    return M
A0=sp.diag(1,1,1,1,1,1,sp.Rational(1,8),sp.Rational(1,8))
L=-sp.diag(0,0,0,0,1,1,1,1)
for cpl in (False,True):
    A=Ax(cpl)
    print('coupling' if cpl else 'original', '| A0*Ax symmetric:', (A0*A-(A0*A).T)==sp.zeros(8,8))
    det=sp.factor((L-lam*A).det()); print('   det(L - lam A_x) =',det)
    print('   eigenvalues of A_x:',[sp.nsimplify(e) for e in A.eigenvals()])
    sol=[s for s in sp.solve(sp.Eq(det,0),lam) if s!=0]; print('   nonzero finite pencil eigenvalues:',[sp.N(s,6) for s in sol])
