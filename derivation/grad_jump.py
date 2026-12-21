"""Uncalibrated slip and jump coefficients alpha_G, beta_G: half-range momentum and energy flux of the Maxwell condition
with Grad's ansatz (only the terms entering the slip and jump relations), d = 2, 3.
Gas in x > 0, wall at x = 0, outward normal nu = -e_x.  Expected: alpha_G = sqrt(2/pi) chi/(2-chi), beta_G = (d+1) alpha_G."""
import sympy as sp
chi, rho, T, Tw, sig, uy, uw, b, gx = sp.symbols('chi rho T T_w sigma u_y u_w b Gamma_x')
for d in (2, 3):
    v = sp.symbols('v1:%d' % (d + 1), real=True); vx, vy = v[0], v[1]; v2 = sum(c**2 for c in v)
    M0 = sp.exp(-v2 / 2) / (2 * sp.pi)**sp.Rational(d, 2)
    Bx = vx * (v2 - (d + 2)) / 2
    g = rho + uy * vy + T * (v2 - d) / 2 + b * vx * vy + gx * Bx / (d + 2)      # Theta_xy = b, Gamma_x = gx
    gw = sig + uw * vy + Tw * (v2 - d) / 2
    refl = g.subs(vx, -vx)
    res = g - (1 - chi) * refl - chi * gw                                         # must vanish for v_x > 0 (incoming)
    def half(f):
        f = sp.expand(f * M0)
        I = sp.integrate(f, (vx, 0, sp.oo))
        for c in v[1:]: I = sp.integrate(I, (c, -sp.oo, sp.oo))
        return sp.simplify(I)
    e_mass = half(vx * res); e_mom = half(vx * vy * res); e_en = half(vx * (v2 - (d + 2)) / 2 * res)
    s = sp.solve([e_mass, e_mom, e_en], [sig, b, gx], dict=True)[0]
    # (Theta nu)_tau = -b = alpha (u_y - u_w),  Gamma_nu = -gx = beta (T - T_w)
    alpha = sp.simplify(-s[b] / (uy - uw)); beta = sp.simplify(-s[gx] / (T - Tw))
    aG = sp.sqrt(2 / sp.pi) * chi / (2 - chi)
    print('d =', d, ' alpha/alpha_G =', sp.simplify(alpha / aG), ' beta/alpha_G =', sp.simplify(beta / aG))
