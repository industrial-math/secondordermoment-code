"""Equilibrium moments <A m>, 2<B m> of BGK to O(eps^2) (relative O(eps)), and remainder flux to O(eps)."""
import sympy as sp, sys
exec(open('grad13_lowmach.py').read().split("rp=1+eps*rho")[0])
rp=1+eps*rho; up=[eps*ui/rp for ui in u]; Tp=1+eps*T/rp-eps**2*uu/(d*rp**2)
logratio=sp.log(rp)-sp.Rational(d,2)*sp.log(Tp)+v2/2-sum((v[i]-up[i])**2 for i in range(d))/(2*Tp)
lr=sp.series(logratio,eps,0,4).removeO()
ratio=sp.expand(sp.series(sp.exp(lr),eps,0,4).removeO())
m=sp.expand((ratio-1)/eps); m=sp.expand(sum(m.coeff(eps,k)*eps**k for k in range(3)))
A=lambda i,j: v[i]*v[j]-(1 if i==j else 0)*v2/d
B=lambda l: v[l]*(v2-(d+2))/2
A11=sp.expand(gmom(A(0,0)*m)); A12=sp.expand(gmom(A(0,1)*m)); B1=sp.expand(2*gmom(B(0)*m))
ex_A12=sp.series(eps*u[0]*u[1]/rp,eps,0,3).removeO()
ex_B1=sp.series(eps*(d+2)*u[0]*T/rp-sp.Rational(2,d)*eps**2*uu*u[0]/rp**2,eps,0,3).removeO()
print('d=',d,' <A m>_12 =',A12,'  matches eps u1u2/(1+eps rho):',sp.simplify(A12-sp.expand(ex_A12))==0)
print('      2<B m>_1 =',B1,'  matches closed form:',sp.simplify(B1-sp.expand(ex_B1))==0)
