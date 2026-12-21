"""Low-Mach expansion of BGK (nu proportional to rho) in the 13-moment (Grad) frame.
f = M0 (1 + eps g),  rho=<g>, u=<v g> (momentum), <|v|^2 g> = d (rho+T),
Theta~ = <A g>, Gamma~ = 2<B g>,  A = v v - |v|^2/d I,  B = v (|v|^2-(d+2))/2.
m = (M[f]/M0 - 1)/eps expanded to O(eps); decompose into the 13-moment space and a remainder r.
Outputs: equilibrium values <A m>, 2<B m>, and the flux moments <v A r>, 2<v B r> of the remainder."""
import sympy as sp, itertools, sys
d=int(sys.argv[1]) if len(sys.argv)>1 else 2
eps=sp.Symbol('epsilon'); rho,T=sp.symbols('rho T'); u=sp.symbols('u1:%d'%(d+1)); v=sp.symbols('v1:%d'%(d+1))
v2=sum(x**2 for x in v); uu=sum(x**2 for x in u)
# Gaussian moments of monomials
def gmom(expr):
    expr=sp.expand(expr); P=sp.Poly(expr,*v); s=0
    for mon,c in P.terms():
        val=1
        for p in mon:
            if p%2: val=0;break
            val*=sp.factorial2(p-1) if p>0 else 1
        s+=c*val
    return sp.simplify(s)
rp=1+eps*rho; up=[eps*ui/rp for ui in u]; Tp=1+eps*T/rp-eps**2*uu/(d*rp**2)
logratio=sp.log(rp)-sp.Rational(d,2)*sp.log(Tp)+v2/2-sum((v[i]-up[i])**2 for i in range(d))/(2*Tp)
# series of exp(logratio) to O(eps^2)
lr=sp.series(logratio,eps,0,3).removeO()
ratio=sp.expand(sp.series(sp.exp(lr),eps,0,3).removeO())
m=sp.expand((ratio-1)/eps)
m=sp.expand(sum(m.coeff(eps,k)*eps**k for k in range(2)))   # m up to O(eps)
# checks: <m>=rho, <v m>=u, <|v|^2 m>=d(rho+T)
print('d=',d)
print(' <m>-rho =',sp.simplify(gmom(m)-rho))
print(' <v m>-u =',[sp.simplify(gmom(v[i]*m)-u[i]) for i in range(d)])
print(' <|v|^2 m>-d(rho+T) =',sp.simplify(gmom(v2*m)-d*(rho+T)))
A=lambda i,j: v[i]*v[j]-(1 if i==j else 0)*v2/d
B=lambda l: v[l]*(v2-(d+2))/2
Am={(i,j):sp.factor(gmom(A(i,j)*m)) for i in range(d) for j in range(d)}
Bm={l:sp.factor(2*gmom(B(l)*m)) for l in range(d)}
print(' <A m>_11 =',Am[(0,0)],'  <A m>_12 =',Am[(0,1)])
print(' 2<B m>_1 =',sp.expand(Bm[0]))
# 13-moment projection of m:  rho + u.v + T(|v|^2-d)/2 + 1/2 Th:A + G.B/(d+2)
Th=sp.Matrix(d,d,lambda i,j: Am[(i,j)]); G=[Bm[l] for l in range(d)]
proj=rho+sum(u[i]*v[i] for i in range(d))+T*(v2-d)/2+sum(Th[i,j]*A(i,j) for i in range(d) for j in range(d))/2+sum(G[l]*B(l) for l in range(d))/(d+2)
r=sp.expand(m-proj)
# r must be orthogonal to the 13-moment space
orth=[gmom(r),*[gmom(v[i]*r) for i in range(d)],gmom(v2*r)]+[gmom(A(i,j)*r) for i in range(d) for j in range(d)]+[gmom(B(l)*r) for l in range(d)]
print(' r orthogonal to 13-space:',all(sp.simplify(x)==0 for x in orth))
print(' r =',sp.factor(r))
vAr={(i,j,k):sp.simplify(gmom(v[k]*A(i,j)*r)) for i in range(d) for j in range(d) for k in range(d)}
print(' <v_k A_ij r> all zero:',all(x==0 for x in vAr.values()))
vBr={(k,l):sp.factor(2*gmom(v[k]*B(l)*r)) for k in range(d) for l in range(d)}
print(' 2<v_k B_l r> =',vBr)
