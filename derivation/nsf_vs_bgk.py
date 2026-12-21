"""Symbolic check of Proposition (Relation to NSF), d = 2: the second-order Chapman-Enskog fluxes of BGK
(proof of Prop. olddiscrepancy) minus those of compressible NSF (mu = eps T_f, kappa = (d+2)/2 eps T_f) written
in the scaled moments are D(grad T0) (stress) and 2 Lap u0 (heat flux).  Prints zero matrices if true."""
import sympy as sp
x,y,c,e=sp.symbols('x y c e'); d=2
psi=sp.Function('psi')(x,y); T0=sp.Function('T0')(x,y); T1=sp.Function('T1')(x,y)
u1=sp.Matrix([sp.Function('a')(x,y),sp.Function('b')(x,y)])
u0=sp.Matrix([sp.diff(psi,y),-sp.diff(psi,x)]); r0=c-T0
X=[x,y]; grad=lambda f: sp.Matrix([sp.diff(f,v) for v in X])
def Jac(u): return sp.Matrix(2,2,lambda i,j: sp.diff(u[i],X[j]))
def Dm(u): J=Jac(u); return J+J.T-sp.Rational(2,d)*(J.trace())*sp.eye(2)
def Am(u): return u*u.T-(u.dot(u))/d*sp.eye(2)
def div(M): return sp.Matrix([sum(sp.diff(M[i,j],X[j]) for j in range(2)) for i in range(2)])
lap=lambda u: sp.Matrix([sp.diff(u[i],x,2)+sp.diff(u[i],y,2) for i in range(2)])
# NSF physical -> scaled, via series in e
r=r0; u=u0+e*u1; T=T0+e*T1; rf=1+e*r
uf=e*u/rf; Tf=1+e*T/rf-e**2*u.dot(u)/(d*rf**2)
Th=(e*Am(u)/rf - Tf*Dm(uf))            # Theta = eps A/rho_f - T_f D(u_f)   (sigma=-eps T_f D(u_f))
q=-e*sp.Rational(d+2,2)*Tf*grad(Tf)
sig=e*Th-e**2*Am(u)/rf
Gn=2*(q+sp.Rational(d+2,2)*e*u*(rf*Tf)/rf + sig*uf + uf*(rf*uf.dot(uf))/2) - e*(d+2)*u   # from total energy flux
co=lambda f: sp.diff(f,e,2).subs(e,0)/2
th2=Th.applyfunc(co)
g2=Gn.applyfunc(lambda f: sp.diff(f,e,3).subs(e,0)/6)
th1=Th.applyfunc(lambda f: sp.diff(f,e).subs(e,0)); g1=Gn.applyfunc(lambda f: sp.diff(f,e,2).subs(e,0)/2)
Th1=Am(u0)-Dm(u0); G1=(d+2)*(u0*T0-grad(T0))
th2B=Jac(u0)*0
# BGK (Prop. 3.4 proof)
Ap=(u0*u1.T+u1*u0.T-2*u0.dot(u1)/d*sp.eye(2))
th2B=Ap-Dm(u1)-r0*Th1-Dm(G1)/(d+2)
g2B=(d+2)*(u0*T1+u1*T0-grad(T1))-sp.Rational(2,d)*u0.dot(u0)*u0-r0*G1-2*div(Th1)-(d+2)*grad(T0**2)
print(sp.simplify(th2B-th2-Dm(grad(T0))))
print(sp.simplify(g2B-g2-2*lap(u0)))
print('first order', sp.simplify(th1-Th1), sp.simplify(g1-G1))
