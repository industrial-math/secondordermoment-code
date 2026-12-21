"""Nonlinear wall test, d = 2: steady planar Couette flow with heated walls (diffuse Maxwell walls).
Fields depend on x in (0,1) only; wall at x=0: u_w0, T_w0; wall at x=1: u_w1, T_w1 (tangential velocity).
 * BGK (nu = rho_f), steady:  v_x g' = ((1+eps rho)/eps) (m - g),  f = M0 (1 + eps g),
   discrete velocities (half-range Gauss in v_x, Gauss-Hermite in v_y), Chebyshev grid in x,
   exact integration of the transport per cell with locally quadratic m;
   fixed point in the moments (rho,u,T) and wall densities, solved by Newton (FD Jacobian, batched).
 * relaxation systems (steady BVP, scipy solve_bvp).
Mass constraint: int rho dx = 0 in both.
"""
import numpy as np, sys
from scipy.integrate import solve_bvp
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kinlib'))
from milne import halfrange_gauss
D = 2

def cc_weights(N):
    """Clenshaw-Curtis weights on x_j = (1 - cos(pi j/N))/2, j=0..N (interval [0,1])."""
    th = np.pi * np.arange(N + 1) / N; w = np.zeros(N + 1); v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1 / (N**2 - 1)
        for k in range(1, N // 2): v -= 2 * np.cos(2 * k * th[1:-1]) / (4 * k**2 - 1)
        v -= np.cos(N * th[1:-1]) / (N**2 - 1)
    else:
        w[0] = w[N] = 1 / N**2
        for k in range(1, (N - 1) // 2 + 1): v -= 2 * np.cos(2 * k * th[1:-1]) / (4 * k**2 - 1)
    w[1:-1] = 2 * v / N
    return w / 2

class BGKCouette:
    def __init__(self, eps, uw, Tw, N=160, nh=16, ny=12, grid=(1.1, 0.004)):
        self.eps = eps; self.uw = uw; self.Tw = Tw
        if grid == 'cheb':
            self.x = (1 - np.cos(np.pi * np.arange(N + 1) / N)) / 2
        else:   # geometric grading from h0 = 1e-3 eps at the walls, capped at hmax; mirrored
            r, hmax = grid; h = 1e-3 * eps; half = [0.0]
            while half[-1] < 0.5:
                half.append(half[-1] + h); h = min(h * r, hmax)
            half = np.array(half) * 0.5 / half[-1]
            self.x = np.concatenate([half, 1 - half[::-1][1:]]); N = len(self.x) - 1
        self.N = N
        xx = self.x; self.cw = np.zeros(N + 1); dxx = np.diff(xx)
        self.cw[:-1] += dxx / 2; self.cw[1:] += dxx / 2                    # trapezoid (mass constraint)
        vp, wp = halfrange_gauss(nh); y, wy = np.polynomial.hermite_e.hermegauss(ny); wy = wy / np.sqrt(2 * np.pi)
        VX, VY = np.meshgrid(vp, y, indexing='ij'); W = np.outer(wp, wy)
        self.vx = VX.ravel(); self.vy = VY.ravel(); self.w = W.ravel()      # positive half; negative = mirror
        # quadratic-interpolation derivative weights for cells [x_j, x_j+1], forward direction
        x = self.x; self.c1a, self.c2, self.c1b, self.idx = [], [], [], []
        for j in range(N):
            ii = [j - 1, j, j + 1] if j >= 1 else [0, 1, 2]
            xs = x[ii]
            def dw(xe):
                # derivative weights of Lagrange quadratic at xe
                l1 = np.zeros(3); l2 = np.zeros(3)
                for a in range(3):
                    o = [b for b in range(3) if b != a]; den = np.prod([xs[a] - xs[b] for b in o])
                    l1[a] = ((xe - xs[o[0]]) + (xe - xs[o[1]])) / den; l2[a] = 2 / den
                return l1, l2
            a1, a2 = dw(x[j]); b1, _ = dw(x[j + 1])
            self.c1a.append(a1); self.c1b.append(b1); self.c2.append(a2); self.idx.append(ii)
        self.c1a = np.array(self.c1a); self.c1b = np.array(self.c1b); self.c2 = np.array(self.c2); self.idx = np.array(self.idx)

    def mratio(self, rho, ux, uy, T, vx, vy):
        e = self.eps; rf = 1 + e * rho; uxf = e * ux / rf; uyf = e * uy / rf
        Tf = 1 + e * T / rf - e**2 * (ux**2 + uy**2) / (D * rf**2)
        X = -((vx - uxf[..., None])**2 + (vy - uyf[..., None])**2) / (2 * Tf[..., None]) + (vx**2 + vy**2) / 2
        return rf[..., None] / Tf[..., None]**(D / 2) * np.exp(X)

    def sweep(self, m, rho, gin):
        """forward sweep for v_x>0 (vx = self.vx); m: (B, N+1, nv), rho: (B, N+1), gin: (B, nv)."""
        e = self.eps; x = self.x; B = m.shape[0]
        g = np.empty_like(m); g[:, 0] = gin
        for j in range(self.N):
            ii = self.idx[j]; mm = m[:, ii]                                   # (B,3,nv)
            m1a = np.einsum('k,bkv->bv', self.c1a[j], mm); m1b = np.einsum('k,bkv->bv', self.c1b[j], mm)
            m2 = np.einsum('k,bkv->bv', self.c2[j], mm)
            nu = 1 + e * 0.5 * (rho[:, j] + rho[:, j + 1])
            k = nu[:, None] / (e * self.vx[None]); dx = x[j + 1] - x[j]
            pa = m[:, j] - m1a / k + m2 / k**2; pb = m[:, j + 1] - m1b / k + m2 / k**2
            g[:, j + 1] = pb + (g[:, j] - pa) * np.exp(-k * dx)
        return g

    def F(self, Z):
        """Z: (B, 4(N+1)+2) = rho, ux, uy, T, s0, s1 -> new values."""
        e = self.eps; n = self.N + 1; B = Z.shape[0]
        rho, ux, uy, T = Z[:, :n], Z[:, n:2*n], Z[:, 2*n:3*n], Z[:, 3*n:4*n]; s0, s1 = Z[:, -2], Z[:, -1]
        vx, vy, w = self.vx, self.vy, self.w
        # v_x > 0 (forward from x=0) and v_x < 0 (backward from x=1, mirrored: v -> -v_x, x -> 1-x)
        mp = (self.mratio(rho, ux, uy, T, vx, vy) - 1) / e
        mn = (self.mratio(rho, ux, uy, T, -vx, vy) - 1) / e
        # discrete conservation: moments 1, v_x, v_y, |v|^2 of m equal those prescribed by (rho,u,T)
        Pp = np.stack([np.ones_like(vx), vx, vy, vx**2 + vy**2], 1); Pn = Pp * np.array([1, -1, 1, 1])
        Gm = Pp.T @ (Pp * w[:, None]) + Pn.T @ (Pn * w[:, None])
        tgt = np.stack([rho, ux, uy, D * (rho + T)], -1)
        cur = np.einsum('bjv,vk->bjk', mp, Pp * w[:, None]) + np.einsum('bjv,vk->bjk', mn, Pn * w[:, None])
        lam = np.linalg.solve(Gm, (tgt - cur)[..., None])[..., 0]
        mp = mp + lam @ Pp.T; mn = (mn + lam @ Pn.T)[:, ::-1]
        def gwall(s, uwv, Twv, vxx):
            # mratio takes the energy perturbation; wall temperature 1 + eps T_w  <=>  energy T_w + eps u_w^2/d
            R = self.mratio(np.zeros(B), np.zeros(B), np.full(B, uwv), np.full(B, Twv + e * uwv**2 / D), vxx, vy)
            return ((1 + e * s[:, None]) * R - 1) / e
        gp = self.sweep(mp, rho, gwall(s0, self.uw[0], self.Tw[0], vx))
        gn = self.sweep(mn, rho[:, ::-1], gwall(s1, self.uw[1], self.Tw[1], -vx))[:, ::-1]
        mom = lambda f: np.einsum('bjv,v->bj', gp, f) + np.einsum('bjv,v->bj', gn, f)
        r = mom(w); ux_ = np.einsum('bjv,v->bj', gp, w * vx) - np.einsum('bjv,v->bj', gn, w * vx)
        uy_ = mom(w * vy); E = mom(w * (vx**2 + vy**2)); T_ = E / D - r
        # wall densities from zero mass flux: flux of incoming = - flux of outgoing
        def snew(gout, uwv, Twv, vin):
            R = self.mratio(np.zeros(B), np.zeros(B), np.full(B, uwv), np.full(B, Twv + e * uwv**2 / D), vin, vy)
            Fo = gout @ (w * vx); FR = R @ (w * vx)        # |v_x| weights (both halves positive)
            # sum_in w vx ((1+eps s)R - 1)/eps = Fo  ->  s
            return ((e * Fo + np.sum(w * vx)) / FR - 1) / e
        s0n = snew(gn[:, 0], self.uw[0], self.Tw[0], vx); s1n = snew(gp[:, -1], self.uw[1], self.Tw[1], -vx)
        self.last = (gp, gn)
        return np.concatenate([r, ux_, uy_, T_, s0n[:, None], s1n[:, None]], 1)

    def solve(self, Z0=None, tol=1e-11, maxit=12, verbose=False):
        n = self.N + 1; nz = 4 * n + 2
        Z = np.zeros(nz) if Z0 is None else Z0.copy()
        if Z0 is None:   # linear profiles as start
            Z[2*n:3*n] = self.uw[0] + (self.uw[1] - self.uw[0]) * self.x
            Z[3*n:4*n] = self.Tw[0] + (self.Tw[1] - self.Tw[0]) * self.x; Z[:n] = -Z[3*n:4*n]
            Z[:n] -= self.cw @ Z[:n]
        cvec = np.zeros(nz); cvec[:n] = self.cw
        for it in range(maxit):
            G = self.F(Z[None])[0] - Z
            res = max(np.max(np.abs(G)), abs(cvec @ Z))
            if verbose: print('  newton', it, res, flush=True)
            if res < tol: break
            h = 1e-6; P = Z[None] + h * np.eye(nz)
            J = np.empty((nz, nz))
            for s in range(0, nz, 128):
                J[:, s:s+128] = ((self.F(P[s:s+128]) - P[s:s+128]) - G[None]).T / h
            A = np.vstack([J, cvec]); b = -np.concatenate([G, [cvec @ Z]])
            Z = Z + np.linalg.lstsq(A, b, rcond=None)[0]
        n_ = n
        return dict(x=self.x, rho=Z[:n_], ux=Z[n_:2*n_], uy=Z[2*n_:3*n_], T=Z[3*n_:4*n_], res=res, Z=Z)

# ---------------- relaxation systems, steady BVP ----------------
def relax_couette(eps, uw, Tw, alpha, beta, model='new', data='full', xs=None):
    """model 'new': (eq:model) with Grad-form BC; data 'full' (calibrated incl. nonlinear terms),
    'lin' (calibrated, linear data only), 'grad' (alpha,beta given, c=u_w, c_T=T_w).
    model 'old': (eq:old) with BC (Th nu)_tau = alpha(u_tau - u_w), G_nu = beta (T - T_w)."""
    e = eps
    def recover(w, Phi, P):
        """new: w = u_y + g_y/4, Phi = T + a/2 + eps T^2, rho = P - T - a  ->  u_y, T, rho, a, g_y."""
        uy, T, rho = w.copy(), Phi.copy(), P - Phi
        for _ in range(60):
            if model == 'new':
                a = -e * uy**2 / (2 * (1 + e * rho)); gy = (4 * e * uy * T - e**2 * uy**3) / (1 + e * rho)
                uy = w - gy / 4; T = Phi - a / 2 - e * T**2; rho = P - T - a
            elif model == 'alg':
                a = -e * uy**2 / (2 * (1 + e * rho)); gy = (4 * e * uy * T * (1 - 2 * e * T) - e**2 * uy**3) / (1 + e * rho - 2 * e * T)
                uy = w - gy / 4; T = Phi - a / 2; rho = P - T - a
            else:
                a = -e * uy**2 / 2; gy = 4 * e * uy * T; uy = w; T = Phi; rho = P - T - a
        return uy, T, rho, a, gy
    def rhs(x, y, p):
        b, gx, P = p; uy, T, rho, a, gy = recover(y[0], y[1], P)
        nu = (1 + e * rho) if model in ('new', 'alg') else np.ones_like(rho)
        nuG = (1 + e * rho - 2 * e * T) if model == 'alg' else nu
        return np.vstack([-nu * b / e, -nuG * gx / (4 * e), rho])
    def bc(ya, yb, p):
        b, gx, P = p; out = []
        for y, s, wall in ((ya, -1, 0), (yb, 1, 1)):
            uy, T, rho, a, gy = recover(np.array([y[0]]), np.array([y[1]]), P); uy, T, rho, a, gy = uy[0], T[0], rho[0], a[0], gy[0]
            if model in ('new', 'alg'):
                if data == 'full':
                    # thermodynamic pressure pbar = rho + T + Theta_xx = P (constant); rho at the wall ~ pbar - T_w
                    # only global pressure and non-characteristic traces: pbar = P, T* = T + 2 Th_nunu/(d+2), rho* = pbar - T*
                    Ts = T + a / 2
                    c = uw[wall] + e * P * uw[wall]; cT = Tw[wall] + e * ((P - Ts) * Tw[wall] + uw[wall]**2 / (D + 2))
                else:
                    c = uw[wall]; cT = Tw[wall]
                out += [s * b - alpha * (uy + gy / 4 - c), s * gx - beta * (T + a / 2 - cT)]
            else:
                if data == 'nl':   # original system with the same variable conversion (momentum/energy -> velocity/temperature)
                    c = uw[wall] * (1 + e * (P - Tw[wall])); cT = Tw[wall] + e * ((P - Tw[wall]) * Tw[wall] + uw[wall]**2 / D)
                else:
                    c = uw[wall]; cT = Tw[wall]
                out += [s * b - alpha * (uy - c), s * gx - beta * (T - cT)]
        return np.array(out + [ya[2], yb[2]])
    x = np.linspace(0, 1, 101)
    y0 = np.vstack([uw[0] + (uw[1] - uw[0]) * x, Tw[0] + (Tw[1] - Tw[0]) * x, 0 * x])
    p0 = np.array([-(uw[1] - uw[0]) * e, -4 * e * (Tw[1] - Tw[0]), (Tw[0] + Tw[1]) / 2])
    sol = solve_bvp(rhs, bc, x, y0, p=p0, tol=1e-12, max_nodes=200000)
    assert sol.success, sol.message
    Y = sol.sol(xs); uy, T, rho, a, gy = recover(Y[0], Y[1], sol.p[2])
    return dict(uy=uy, T=T, rho=rho, Txy=sol.p[0], Gx=sol.p[1])

def kinetic_extrap(eps, uw, Tw, xs):
    from scipy.interpolate import interp1d
    out = []
    for g in ((1.2, 0.008), (1.1, 0.004)):
        k = BGKCouette(eps, uw, Tw, grid=g).solve(maxit=6)
        out.append({q: interp1d(k['x'], k[q], kind='cubic')(xs) for q in ('uy', 'T', 'rho')})
    return {q: (4 * out[1][q] - out[0][q]) / 3 for q in out[0]}, max(abs(out[1][q] - out[0][q]).max() / 3 for q in out[0])

def kinetic_cached(eps, uw, Tw, xs, tag):
    import os
    f = f'couette_kin_{tag}_{eps}.npz'
    if os.path.exists(f):
        d = np.load(f); return {q: d[q] for q in ('uy', 'T', 'rho')}, float(d['disc'])
    kin, disc = kinetic_extrap(eps, uw, Tw, xs)
    np.savez(f, disc=disc, **kin); return kin, disc

VARIANTS = (('alg/full', dict(model='alg', data='full')), ('alg/lin', dict(model='alg', data='lin')),
            ('alg/unc', dict(model='alg', data='grad')), ('grad/full', dict(model='new', data='full')),
            ('old', dict(model='old')), ('old/nl', dict(model='old', data='nl')))

if __name__ == "__main__":
    import json
    zu, zT = 1.437112, 1.955718; al, be = 1 / zu, (D + 2) / zT
    aG = np.sqrt(2 / np.pi); bG = (D + 1) * aG
    cases = {'I': ((-1., 1.), (-1., 1.)), 'II': ((-1., 1.), (0., 2.)), 'U': ((-1., 1.), (0., 0.)), 'T': ((0., 0.), (-1., 1.))}
    which = sys.argv[1:] or ['I', 'II']
    xs = np.linspace(0.25, 0.75, 11)
    for c in which:
        uw, Tw = cases[c]; res = {}
        print(f"case {c}: u_w = {uw}, T_w = {Tw}: max error on [0.25,0.75] in u_y, T, rho", flush=True)
        for eps in (0.1, 0.05, 0.02, 0.01, 0.005):
            kin, disc = kinetic_cached(eps, uw, Tw, xs, c)
            line = f" eps={eps:6.3f} (kin {disc:.0e}) |"; res[eps] = {}
            for lab, kw in VARIANTS:
                a_, b_ = (aG, bG) if lab == 'alg/unc' else (al, be)
                r = relax_couette(eps, uw, Tw, a_, b_, xs=xs, **kw)
                errs = [float(np.max(np.abs(r[q] - kin[q]))) for q in ('uy', 'T', 'rho')]
                res[eps][lab] = errs; line += f" {lab}: " + " ".join(f"{v:.2e}" for v in errs) + " |"
            print(line, flush=True)
        json.dump({str(k): v for k, v in res.items()}, open(f'couette_{c}.json', 'w'))
