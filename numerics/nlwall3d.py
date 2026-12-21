"""Couette test of Section 7.3 with velocity dimension d = 3 (monatomic gas), BGK with nu_c = rho_f.
Planar Couette flow: f depends on (x, v_x, v_y, v_z), and v_z enters only through |v|^2.  With
m(v_z) = exp(-v_z^2/2)/sqrt(2 pi) and f = M0 (1 + eps g) we use the reduced distributions
    a = int g m dv_z,   b = int (v_z^2 - 1) g m dv_z,
which satisfy the same transport equation as g with the reduced equilibria
    a_eq = (R - 1)/eps,  b_eq = (T_f - 1) R/eps,   R = rho_f/T_f exp(-|v-u_f|^2/(2T_f) + |v|^2/2)  (v in-plane),
(exact reduction, cf. Chu).  Moments: rho = <a>, u = <v a>, 3(rho+T) = <|v|^2 a> + <a + b>.
Discretization, grids, extrapolation and wall treatment as in nlwall.py (BGKCouette).
The relaxation systems use relax_couette generalized to d (relax_couette_d below).
Usage: python3 nlwall3d.py I II   ->  couette3d_{case}.json, cached couette3d_kin_{case}_{eps}.npz
"""
import numpy as np, sys, os
from scipy.integrate import solve_bvp
from nlwall import BGKCouette
D = 3

class BGKCouette3(BGKCouette):
    def rr(self, rho, ux, uy, T, vx, vy):
        e = self.eps; rf = 1 + e * rho; uxf = e * ux / rf; uyf = e * uy / rf
        Tf = 1 + e * T / rf - e**2 * (ux**2 + uy**2) / (D * rf**2)
        X = -((vx - uxf[..., None])**2 + (vy - uyf[..., None])**2) / (2 * Tf[..., None]) + (vx**2 + vy**2) / 2
        return rf[..., None] / Tf[..., None] * np.exp(X), Tf, rf, uxf, uyf

    def F(self, Z):
        e = self.eps; n = self.N + 1; B = Z.shape[0]
        rho, ux, uy, T = Z[:, :n], Z[:, n:2*n], Z[:, 2*n:3*n], Z[:, 3*n:4*n]; s0, s1 = Z[:, -2], Z[:, -1]
        vx, vy, w = self.vx, self.vy, self.w
        Rp, Tf, rf, uxf, uyf = self.rr(rho, ux, uy, T, vx, vy); Rn = self.rr(rho, ux, uy, T, -vx, vy)[0]
        ap = (Rp - 1) / e; an = (Rn - 1) / e
        bp = (Tf[..., None] - 1) * Rp / e; bn = (Tf[..., None] - 1) * Rn / e
        # discrete conservation: in-plane moments 1, v_x, v_y, v_x^2+v_y^2 of a; <b> for the v_z energy
        Pp = np.stack([np.ones_like(vx), vx, vy, vx**2 + vy**2], 1); Pn = Pp * np.array([1, -1, 1, 1])
        Gm = Pp.T @ (Pp * w[:, None]) + Pn.T @ (Pn * w[:, None])
        Ep = (rf * (2 * Tf + uxf**2 + uyf**2) - 2) / e; Ez = (rf * Tf - 1) / e - rho
        tgt = np.stack([rho, ux, uy, Ep], -1)
        cur = np.einsum('bjv,vk->bjk', ap, Pp * w[:, None]) + np.einsum('bjv,vk->bjk', an, Pn * w[:, None])
        lam = np.linalg.solve(Gm, (tgt - cur)[..., None])[..., 0]
        ap = ap + lam @ Pp.T; an = (an + lam @ Pn.T)[:, ::-1]
        sw = 2 * np.sum(w); lb = (Ez - (bp @ w + bn @ w)) / sw
        bp = bp + lb[..., None]; bn = (bn + lb[..., None])[:, ::-1]
        def gwall(s, uwv, Twv, vxx):
            R, Tfw, _, _, _ = self.rr(np.zeros(B), np.zeros(B), np.full(B, uwv), np.full(B, Twv + e * uwv**2 / D), vxx, vy)
            return ((1 + e * s[:, None]) * R - 1) / e, (1 + e * s[:, None]) * (Tfw[:, None] - 1) * R / e
        aw0, bw0 = gwall(s0, self.uw[0], self.Tw[0], vx); aw1, bw1 = gwall(s1, self.uw[1], self.Tw[1], -vx)
        # transport: one sweep for a and b together (stacked along the batch axis)
        rr2 = np.concatenate([rho, rho]); rrev = rr2[:, ::-1]
        gp = self.sweep(np.concatenate([ap, bp]), rr2, np.concatenate([aw0, bw0]))
        gn = self.sweep(np.concatenate([an, bn]), rrev, np.concatenate([aw1, bw1]))[:, ::-1]
        gpa, gpb, gna, gnb = gp[:B], gp[B:], gn[:B], gn[B:]
        mom = lambda fp, fn, f: np.einsum('bjv,v->bj', fp, f) + np.einsum('bjv,v->bj', fn, f)
        r = mom(gpa, gna, w); ux_ = np.einsum('bjv,v->bj', gpa, w * vx) - np.einsum('bjv,v->bj', gna, w * vx)
        uy_ = mom(gpa, gna, w * vy); E = mom(gpa, gna, w * (vx**2 + vy**2 + 1)) + mom(gpb, gnb, w); T_ = E / D - r
        def snew(gout, uwv, Twv, vin):
            R = self.rr(np.zeros(B), np.zeros(B), np.full(B, uwv), np.full(B, Twv + e * uwv**2 / D), vin, vy)[0]
            Fo = gout @ (w * vx); FR = R @ (w * vx)
            return ((e * Fo + np.sum(w * vx)) / FR - 1) / e
        s0n = snew(gna[:, 0], self.uw[0], self.Tw[0], vx); s1n = snew(gpa[:, -1], self.uw[1], self.Tw[1], -vx)
        return np.concatenate([r, ux_, uy_, T_, s0n[:, None], s1n[:, None]], 1)

def relax_couette_d(eps, uw, Tw, alpha, beta, d=3, model='alg', data='full', xs=None):
    """relax_couette of nlwall.py for general velocity dimension d (same variants)."""
    e = eps; k1 = 1 / (d + 2); k2 = 2 / (d + 2)
    def recover(w, Phi, P):
        uy, T, rho = w.copy(), Phi.copy(), P - Phi
        for _ in range(80):
            if model == 'alg':
                a = -e * uy**2 / (d * (1 + e * rho))
                gy = ((d + 2) * e * uy * T * (1 - 2 * e * T) - 2 / d * e**2 * uy**3) / (1 + e * rho - 2 * e * T)
                uy = w - k1 * gy; T = Phi - k2 * a; rho = P - T - a
            else:
                a = -e * uy**2 / d; gy = (d + 2) * e * uy * T; uy = w; T = Phi; rho = P - T - a
        return uy, T, rho, a, gy
    def rhs(x, y, p):
        b, gx, P = p; uy, T, rho, a, gy = recover(y[0], y[1], P)
        nu = (1 + e * rho) if model == 'alg' else np.ones_like(rho)
        nuG = (1 + e * rho - 2 * e * T) if model == 'alg' else nu
        return np.vstack([-nu * b / e, -nuG * gx / ((d + 2) * e), rho])
    def bc(ya, yb, p):
        b, gx, P = p; out = []
        for y, s, wall in ((ya, -1, 0), (yb, 1, 1)):
            uy, T, rho, a, gy = [v[0] for v in recover(np.array([y[0]]), np.array([y[1]]), P)]
            if model == 'alg':
                if data == 'full':
                    Ts = T + k2 * a
                    c = uw[wall] + e * P * uw[wall]; cT = Tw[wall] + e * ((P - Ts) * Tw[wall] + uw[wall]**2 / (d + 2))
                else:
                    c = uw[wall]; cT = Tw[wall]
                out += [s * b - alpha * (uy + k1 * gy - c), s * gx - beta * (T + k2 * a - cT)]
            else:
                if data == 'nl':
                    c = uw[wall] * (1 + e * (P - Tw[wall])); cT = Tw[wall] + e * ((P - Tw[wall]) * Tw[wall] + uw[wall]**2 / d)
                else:
                    c = uw[wall]; cT = Tw[wall]
                out += [s * b - alpha * (uy - c), s * gx - beta * (T - cT)]
        return np.array(out + [ya[2], yb[2]])
    x = np.linspace(0, 1, 101)
    y0 = np.vstack([uw[0] + (uw[1] - uw[0]) * x, Tw[0] + (Tw[1] - Tw[0]) * x, 0 * x])
    p0 = np.array([-(uw[1] - uw[0]) * e, -(d + 2) * e * (Tw[1] - Tw[0]), (Tw[0] + Tw[1]) / 2])
    sol = solve_bvp(rhs, bc, x, y0, p=p0, tol=1e-12, max_nodes=200000)
    assert sol.success, sol.message
    Y = sol.sol(xs); uy, T, rho, a, gy = recover(Y[0], Y[1], sol.p[2])
    return dict(uy=uy, T=T, rho=rho)

def kinetic3_cached(eps, uw, Tw, xs, tag):
    from scipy.interpolate import interp1d
    f = f'couette3d_kin_{tag}_{eps}.npz'
    if os.path.exists(f):
        d = np.load(f); return {q: d[q] for q in ('uy', 'T', 'rho')}, float(d['disc'])
    out = []
    for g in ((1.2, 0.008), (1.1, 0.004)):
        k = BGKCouette3(eps, uw, Tw, grid=g).solve(maxit=8)
        print(f'   bgk d=3 eps={eps} grid={g} newton res {k["res"]:.1e}', flush=True)
        out.append({q: interp1d(k['x'], k[q], kind='cubic')(xs) for q in ('uy', 'T', 'rho')})
    kin = {q: (4 * out[1][q] - out[0][q]) / 3 for q in out[0]}
    disc = max(abs(out[1][q] - out[0][q]).max() / 3 for q in out[0])
    np.savez(f, disc=disc, **kin); return kin, disc

VARIANTS = (('alg/full', dict(model='alg', data='full')), ('alg/lin', dict(model='alg', data='lin')),
            ('alg/unc', dict(model='alg', data='grad')), ('old', dict(model='old')), ('old/nl', dict(model='old', data='nl')))

if __name__ == "__main__":
    import json
    from nsf_couette import nsf_couette
    zu, zT = 1.437112, 1.842329; al, be = 1 / zu, (D + 2) / zT
    aG = np.sqrt(2 / np.pi); bG = (D + 1) * aG
    cases = {'I': ((-1., 1.), (-1., 1.)), 'II': ((-1., 1.), (0., 2.))}
    xs = np.linspace(0.25, 0.75, 11)
    for c in sys.argv[1:] or ['I', 'II']:
        uw, Tw = cases[c]; res = {}
        print(f"case {c} (d=3): u_w = {uw}, T_w = {Tw}: max error on [0.25,0.75] in u_y, T, rho", flush=True)
        for eps in (0.1, 0.05, 0.02, 0.01, 0.005):
            kin, disc = kinetic3_cached(eps, uw, Tw, xs, c)
            line = f" eps={eps:6.3f} (kin {disc:.0e}) |"; res[eps] = {}
            for lab, kw in VARIANTS:
                a_, b_ = (aG, bG) if lab == 'alg/unc' else (al, be)
                r = relax_couette_d(eps, uw, Tw, a_, b_, d=D, xs=xs, **kw)
                errs = [float(np.max(np.abs(r[q] - kin[q]))) for q in ('uy', 'T', 'rho')]
                res[eps][lab] = errs; line += f" {lab}: " + " ".join(f"{v:.2e}" for v in errs) + " |"
            r = nsf_couette(eps, uw, Tw, D=D, zT=zT, lam='local', xs=xs)
            errs = [float(np.max(np.abs(r[q] - kin[q]))) for q in ('uy', 'T', 'rho')]
            res[eps]['nsf'] = errs; line += " nsf: " + " ".join(f"{v:.2e}" for v in errs) + " |"
            print(line, flush=True)
        json.dump({str(k): v for k, v in res.items()}, open(f'couette3d_{c}.json', 'w'))
