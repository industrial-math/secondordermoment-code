import sympy as sp
exec(open('coupled3d.py').read().split('lam=sp.Symbol')[0])
for d in (2,3):
    U,A,A0,xi,n=build(d,True)
    Ae1=A.subs({xi[0]:1,**{x:0 for x in xi[1:]}})
    Uv=sp.Matrix(U); q=sp.expand((Uv.T*A0*Ae1*Uv)[0])
    rho,u,T=U[0],U[1:d+1],U[d+1]; g=U[-d:]
    # Theta~ nu components for nu=e1: Th[0,j]
    th=[s for s in U[d+2:-d]]
    # reconstruct Th row 0
    names=[str(s) for s in th]
    def Th(i,j):
        a,b=min(i,j),max(i,j)
        if a==b==d-1: return -sum(Th(k,k) for k in range(d-1))
        return sp.Symbol('th%d%d'%(a+1,b+1))
    Thnu=[Th(0,j) for j in range(d)]
    qf=2*u[0]*(rho+T)+2*sum(u[j]*Thnu[j] for j in range(d))+T*g[0]+sp.Rational(2,d+2)*sum(g[j]*Thnu[j] for j in range(d))
    print('d=',d,' q_nu = original + 2/(d+2) Gamma~.(Theta~ nu):',sp.simplify(q-sp.expand(qf))==0)
    # with u_nu=0: check factorized form
    qs=sp.expand(qf.subs(u[0],0))
    fac=2*sum(Thnu[j]*(u[j]+g[j]/(d+2)) for j in range(1,d))+g[0]*(T+sp.Rational(2,d+2)*Thnu[0])
    print('   with u_nu=0: = 2(Th nu)_tau.(u_tau+G_tau/(d+2)) + G_nu (T + 2 Th_nunu/(d+2)):',sp.simplify(qs-sp.expand(fac))==0)
