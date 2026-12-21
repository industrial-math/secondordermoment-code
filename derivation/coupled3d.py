import sympy as sp
def build(d,coupling):
    rho=sp.Symbol('rho'); u=sp.symbols('u1:%d'%(d+1)); T=sp.Symbol('T')
    th={}; comps=[]
    for i in range(d):
        for j in range(i,d):
            if i==j and i==d-1: continue
            s=sp.Symbol('th%d%d'%(i+1,j+1)); th[(i,j)]=s; th[(j,i)]=s; comps.append(((i,j),s))
    th[(d-1,d-1)]=-sum(th[(i,i)] for i in range(d-1))
    Th=sp.Matrix(d,d,lambda i,j: th[(i,j)])
    g=sp.symbols('g1:%d'%(d+1)); U=[rho,*u,T]+[s for _,s in comps]+list(g); n=len(U)
    xi=sp.symbols('x1:%d'%(d+1)); uv=sp.Matrix(u); gv=sp.Matrix(g); X=sp.Matrix(xi)
    divu=(X.T*uv)[0]
    f_rho=divu; f_u=Th*X+X*(rho+T); f_T=sp.Rational(2,d)*divu+sp.Rational(1,d)*(X.T*gv)[0]
    D=lambda w: X*w.T+w*X.T-sp.Rational(2,d)*(X.T*w)[0]*sp.eye(d)
    Dth=D(uv); f_g=(d+2)*X*T
    if coupling:
        Dth=Dth+D(gv)/(d+2)        # Theta~ eq: + 1/(d+2) D(Gamma~)
        f_g=f_g+2*Th*X             # Gamma~ eq: + 2 div Theta~
    f_th=[Dth[i,j] for (i,j),_ in comps]
    F=[f_rho,*f_u,f_T]+f_th+list(f_g)
    A=sp.Matrix([[sp.diff(Fi,Uj) for Uj in U] for Fi in F])
    G=sp.hessian(sum(Th[i,j]**2 for i in range(d) for j in range(d))/2,[s for _,s in comps])
    A0=sp.diag(1,*[1]*d,sp.Rational(d,2),G/2,*[sp.Rational(1,2*(d+2))]*d)
    return U,A,A0,xi,n
lam=sp.Symbol('lam')
for d in (2,3):
    U,A,A0,xi,n=build(d,True)
    print('d=',d,'coupled: A0 A(xi) symmetric:',sp.simplify(A0*A-(A0*A).T)==sp.zeros(n,n))
    Ae1=A.subs({xi[0]:1,**{x:0 for x in xi[1:]}})
    ev=Ae1.eigenvals(); pos=sum(m for e,m in ev.items() if sp.N(e)>1e-12); neg=sum(m for e,m in ev.items() if sp.N(e)<-1e-12)
    print('  eigenvalues A_e1 (pos,neg,zero):',pos,neg,n-pos-neg)
    L=sp.diag(*([0]*(d+2)+[-1]*(n-d-2)))
    print('  det(L-lam A_e1)=',sp.factor((L-lam*Ae1).det()))
