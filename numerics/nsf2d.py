"""Steady compressible Navier-Stokes-Fourier with first-order kinetic slip, jump, creep and strain-jump
conditions in the two-dimensional channel of Section 7.4 (the standard slip-flow model), for BGK with
nu_c = rho_f, d = 2.  Baseline for Table tab:wall2d.

Physical variables rho_f = 1 + eps r, T_f = 1 + eps th, u_f = eps w, p_f = rho_f T_f = 1 + eps (P + eps phi)
(P: thermodynamic pressure, a scalar unknown; phi: hydrodynamic pressure, mean zero).
Chapman-Enskog coefficients of (eq:bgk): mu = eps T_f, kappa = (d+2)/2 eps T_f (Pr = 1), traceless stress
mu D(u_f), D(w) = grad w + grad w^T - div w I.  Divided by eps^2, the steady equations are
    div(rho_f w) = 0,
    rho_f (w.grad) w + grad phi = div(T_f D(w)),
    (d+2)/2 rho_f w.grad th + eps div(rho_f w |w|^2/2) = (d+2)/2 div(T_f grad th) + eps div(T_f D(w) w),
(the energy equation uses the continuity equation).  Wall conditions (eq:kinslip), with the slip and jump
lengths taken with the local mean free path at the wall, eps sqrt(T_f)/rho_f, as in the Couette test:
    w_n = 0,
    w_tau - u_w = eps ( zeta_u sqrt(T_f)/rho_f dn w_tau + K dtau T_w / rho_f ),
    th - T_w   = eps ( zeta_T sqrt(T_f)/rho_f dn th + zeta_s T_f/rho_f S ),
with S = dn w_n of the gas (smode='dnun', as written in eq:kinslip; default).  Variants that agree with it to
first order: smode='strain', S = (dn w_n - dtau w_tau)/2 (normal component of D(w)/2), and smode='data',
S = -dtau u_w (wall data); lam='ref' replaces sqrt(T_f)/rho_f, 1/rho_f and T_f/rho_f by 1.  All variants
differ by O(eps^2) in the wall conditions.  Mass: int r = 0.

Discretization: staggered finite differences in x (cell centres: phi, th, w_y; faces: w_x; second-order
one-sided differences at the walls, with the wall traces of w_y and th as unknowns), pseudo-spectral in y.
Newton's method with a finite-difference Jacobian (column colouring), bordered by the mass constraint, the
mean of phi and the mean of its y-Nyquist component (multipliers in the continuity equation, zero at the
solution up to round-off; the Nyquist mode of phi is otherwise undetermined, since the y-derivative drops it).
Output in the scaled moment variables of (eq:phys): rho = r, u = rho_f w, T = rho_f th + eps |u|^2/(d rho_f).
Usage: python3 nsf2d.py   -> nsf2d.json (errors against the 2D BGK reference of wall2d_compare2.py), nsf2d.txt
"""
import numpy as np, json, sys, time
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.interpolate import interp1d
from wall2d_case import WALLS

ZU, ZT, KC, ZS = 1.437112, 1.955718, 0.766323, 0.844585      # Table tab:coeffs, chi = 1, d = 2
D = 2
# derivative weights at s = 0 from nodes s = 0, h/2, 3h/2 (times 1/h), and at s = h/2 from the same nodes
_n = np.array([0.0, 0.5, 1.5])
def _w(s0):
    V = np.vander(_n - s0, 3, increasing=True).T; e = np.zeros(3); e[1] = 1; return np.linalg.solve(V, e)
A_WALL, B_C0 = _w(0.0), _w(0.5)


class NSF2D:
    def __init__(self, eps, walls=WALLS, N=64, Ny=12, lam='local', smode='dnun'):
        self.smode = smode
        self.e, self.N, self.Ny, self.h, self.lam = eps, N, Ny, 1.0 / N, lam
        self.y = np.arange(Ny) / Ny
        self.nyq = (-1.0) ** np.arange(Ny) if Ny % 2 == 0 else 0 * self.y
        k = np.fft.fftfreq(Ny, 1 / Ny) * 2 * np.pi
        if Ny % 2 == 0: k[Ny // 2] = 0
        self.ky = k
        self.uw0, self.Tw0 = walls['uw0'](self.y), walls['Tw0'](self.y)
        self.uw1, self.Tw1 = walls['uw1'](self.y), walls['Tw1'](self.y)
        self.dTw0, self.dTw1 = self.Dy(self.Tw0), self.Dy(self.Tw1)
        n, m = N * Ny, (N - 1) * Ny
        # unknown layout: phi, th, wy (N x Ny), wx (N-1 x Ny), wy0, wy1, th0, th1 (Ny), P, lam_c
        self.sl = {}; o = 0
        for name, size in (('phi', n), ('th', n), ('wy', n), ('wx', m), ('wy0', Ny), ('wy1', Ny),
                           ('th0', Ny), ('th1', Ny), ('P', 1), ('lc', 1), ('lc2', 1)):
            self.sl[name] = slice(o, o + size); o += size
        self.n = o

    def Dy(self, f):
        return np.fft.ifft(1j * self.ky * np.fft.fft(f, axis=-1), axis=-1).real

    def unpack(self, Z):
        N, Ny = self.N, self.Ny; g = lambda k, s: Z[self.sl[k]].reshape(s)
        return (g('phi', (N, Ny)), g('th', (N, Ny)), g('wy', (N, Ny)), g('wx', (N - 1, Ny)), g('wy0', Ny),
                g('wy1', Ny), g('th0', Ny), g('th1', Ny), Z[self.sl['P']][0], Z[self.sl['lc']][0] + Z[self.sl['lc2']][0] * self.nyq)

    def fields(self, Z):
        e, h, N = self.e, self.h, self.N
        phi, th, wy, wx, wy0, wy1, th0, th1, P, lc = self.unpack(Z)
        Dy = self.Dy
        rho = (1 + e * (P + e * phi)) / (1 + e * th); T = 1 + e * th
        phw0 = (15 * phi[0] - 10 * phi[1] + 3 * phi[2]) / 8; phw1 = (15 * phi[-1] - 10 * phi[-2] + 3 * phi[-3]) / 8
        rw0 = (1 + e * (P + e * phw0)) / (1 + e * th0); rw1 = (1 + e * (P + e * phw1)) / (1 + e * th1)
        Tw0, Tw1 = 1 + e * th0, 1 + e * th1
        z = np.zeros((1, self.Ny))
        wxf = np.vstack([z, wx, z])                                           # all faces, N+1
        av = lambda c, a, b: np.vstack([a[None], 0.5 * (c[1:] + c[:-1]), b[None]])
        rf, Tf, wyf, thf = av(rho, rw0, rw1), av(T, Tw0, Tw1), av(wy, wy0, wy1), av(th, th0, th1)
        def dxf(c, a, b):                                                     # d/dx at faces
            d0 = (A_WALL[0] * a + A_WALL[1] * c[0] + A_WALL[2] * c[1]) / h
            d1 = -(A_WALL[0] * b + A_WALL[1] * c[-1] + A_WALL[2] * c[-2]) / h
            return np.vstack([d0[None], np.diff(c, axis=0) / h, d1[None]])
        def dxc(c, a, b):                                                     # d/dx at centres
            d = np.empty_like(c); d[1:-1] = (c[2:] - c[:-2]) / (2 * h)
            d[0] = (B_C0[0] * a + B_C0[1] * c[0] + B_C0[2] * c[1]) / h
            d[-1] = -(B_C0[0] * b + B_C0[1] * c[-1] + B_C0[2] * c[-2]) / h
            return d
        return locals()

    def residual(self, Z):
        F = self.fields(Z); e, h = self.e, self.h
        phi, th, wy, rho, T, wxf, rf, Tf, wyf, thf = (F[k] for k in ('phi', 'th', 'wy', 'rho', 'T', 'wxf', 'rf', 'Tf', 'wyf', 'thf'))
        Dy, dxf, dxc = self.Dy, F['dxf'], F['dxc']
        wy0, wy1, th0, th1, lc = F['wy0'], F['wy1'], F['th0'], F['th1'], F['lc']
        dwx_c = np.diff(wxf, axis=0) / h; wx_c = 0.5 * (wxf[1:] + wxf[:-1])
        dyy_c = Dy(wy); Dxx_c = dwx_c - dyy_c
        dwy_f = dxf(wy, wy0, wy1); dth_f = dxf(th, th0, th1)
        Dxy_f = Dy(wxf) + dwy_f
        dwy_c = dxc(wy, wy0, wy1); dth_c = dxc(th, th0, th1)
        Dxy_c = Dy(wx_c) + dwy_c
        # wall dx w_x (one-sided, second order) and Dxx at faces
        dwx0 = (4 * wxf[1] - wxf[2]) / (2 * h); dwx1 = (4 * wxf[-2] - wxf[-3]) / (2 * h)
        Dxx_f = np.vstack([(dwx0 - Dy(wy0))[None], 0.5 * (Dxx_c[1:] + Dxx_c[:-1]), (dwx1 - Dy(wy1))[None]])
        # continuity
        Rc = np.diff(rf * wxf, axis=0) / h + Dy(rho * wy) + lc
        # x-momentum at interior faces
        dwx_f = (wxf[2:] - wxf[:-2]) / (2 * h)
        Rx = (rf[1:-1] * (wxf[1:-1] * dwx_f + wyf[1:-1] * Dy(wxf[1:-1])) + np.diff(phi, axis=0) / h
              - (np.diff(T * Dxx_c, axis=0) / h + Dy(Tf[1:-1] * Dxy_f[1:-1])))
        # y-momentum at centres
        Ry = rho * (wx_c * dwy_c + wy * dyy_c) + Dy(phi) - (np.diff(Tf * Dxy_f, axis=0) / h + Dy(-T * Dxx_c))
        # energy at centres
        k2 = (D + 2) / 2
        w2f = wxf**2 + wyf**2; w2c = wx_c**2 + wy**2
        Vx = Tf * (Dxx_f * wxf + Dxy_f * wyf); Vy = T * (Dxy_c * wx_c - Dxx_c * wy)
        RE = (k2 * rho * (wx_c * dth_c + wy * Dy(th))
              + e * (np.diff(rf * wxf * w2f / 2, axis=0) / h + Dy(rho * wy * w2c / 2))
              - k2 * (np.diff(Tf * dth_f, axis=0) / h + Dy(T * Dy(th)))
              - e * (np.diff(Vx, axis=0) / h + Dy(Vy)))
        # wall conditions; dn = +dx at x=0, -dx at x=1; S = (dn w_n - dtau w_tau)/2 = (dx w_x - dy w_y)/2 at both walls
        loc = self.lam == 'local'
        B = []
        for (wyw, thw, uw, Tw, dTw, rw, Tww, sgn, dwx) in ((wy0, th0, self.uw0, self.Tw0, self.dTw0, F['rw0'], F['Tw0'], 1, dwx0),
                                                         (wy1, th1, self.uw1, self.Tw1, self.dTw1, F['rw1'], F['Tw1'], -1, dwx1)):
            j = 0 if sgn == 1 else -1
            dnwy = sgn * dwy_f[j]; dnth = sgn * dth_f[j]; S = {'strain': 0.5 * (dwx - Dy(wyw)), 'dnun': dwx, 'data': -Dy(uw)}[self.smode]
            l1 = np.sqrt(Tww) / rw if loc else 1.0; l2 = 1 / rw if loc else 1.0; l3 = Tww / rw if loc else 1.0
            B += [wyw - uw - e * (ZU * l1 * dnwy + KC * l2 * dTw), thw - Tw - e * (ZT * l1 * dnth + ZS * l3 * S)]
        mass = np.sum((rho - 1) / e) / (self.N * self.Ny); pm = np.mean(phi); pn = np.mean(phi * self.nyq)
        return np.concatenate([Rc.ravel(), RE.ravel(), Ry.ravel(), Rx.ravel(), B[0], B[2], B[1], B[3], [mass, pm, pn]])

    def row_x(self):
        N, Ny = self.N, self.Ny; ic = np.repeat(np.arange(N), Ny); ifc = np.repeat(np.arange(N - 1), Ny)
        return np.concatenate([ic, ic, ic, ifc, np.full(Ny, -1), np.full(Ny, N), np.full(Ny, -1), np.full(Ny, N), [-99, -99, -99]])

    def col_x(self):
        N, Ny = self.N, self.Ny; ic = np.repeat(np.arange(N), Ny); ifc = np.repeat(np.arange(N - 1), Ny)
        return np.concatenate([ic, ic, ic, ifc, np.full(4 * Ny + 3, -99)])

    def jacobian(self, Z, R0, W=3, M=7):
        """finite-difference Jacobian; local columns (fields) by colouring with x-index mod M, the rest dense."""
        N, Ny = self.N, self.Ny; rx = self.row_x(); cx = self.col_x()
        nloc = 3 * N * Ny + (N - 1) * Ny
        yid = np.concatenate([np.tile(np.arange(Ny), N)] * 3 + [np.tile(np.arange(Ny), N - 1)])
        fid = np.concatenate([np.full(N * Ny, k) for k in range(3)] + [np.full((N - 1) * Ny, 3)])
        rows, cols, vals = [], [], []
        dense_rows = rx == -99
        for f in range(4):
            for jy in range(Ny):
                for c in range(M):
                    idx = np.where((fid == f) & (yid == jy) & (cx[:nloc] % M == c))[0]
                    if idx.size == 0: continue
                    dz = 1e-7 * (1 + np.abs(Z[idx])); Zp = Z.copy(); Zp[idx] += dz
                    dR = self.residual(Zp) - R0
                    # attribute each row to the perturbed column at distance <= W in x (unique since M > 2W)
                    colx = cx[idx]; pos = np.full(N + 2 * W + 2, -1); pos[colx + W] = np.arange(idx.size)
                    for off in range(-W, W + 1):
                        tgt = rx + off
                        ok = (~dense_rows) & (tgt >= 0) & (tgt < N) & (tgt % M == c)
                        r = np.where(ok)[0]; p = pos[tgt[r] + W]; good = p >= 0; r, p = r[good], p[good]
                        rows.append(r); cols.append(idx[p]); vals.append(dR[r] / dz[p])
        # global rows (mass, mean phi) analytic per column, dense columns by single perturbations
        Fz = self.fields(Z); e = self.e
        rho = Fz['rho']; th = Fz['th']
        dmass_dphi = (e * e / (1 + e * th)) / e / (N * Ny); dmass_dth = (-e * rho / (1 + e * th)) / e / (N * Ny)
        nr = len(R0)
        rows += [np.full(N * Ny, nr - 3)] * 2 + [np.full(N * Ny, nr - 2), np.full(N * Ny, nr - 1)]
        cols += [np.arange(self.sl['phi'].start, self.sl['phi'].stop), np.arange(self.sl['th'].start, self.sl['th'].stop),
                 np.arange(self.sl['phi'].start, self.sl['phi'].stop), np.arange(self.sl['phi'].start, self.sl['phi'].stop)]
        vals += [dmass_dphi.ravel(), dmass_dth.ravel(), np.full(N * Ny, 1.0 / (N * Ny)), np.tile(self.nyq, N) / (N * Ny)]
        for j in range(nloc, self.n):
            dz = 1e-7 * (1 + abs(Z[j])); Zp = Z.copy(); Zp[j] += dz
            dR = (self.residual(Zp) - R0) / dz; r = np.where(dR != 0)[0]
            rows.append(r); cols.append(np.full(r.size, j)); vals.append(dR[r])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nr, self.n))

    def guess(self):
        Z = np.zeros(self.n); N, Ny = self.N, self.Ny
        xc = (np.arange(N) + 0.5) / N
        th = np.outer(1 - xc, self.Tw0) + np.outer(xc, self.Tw1)
        Z[self.sl['th']] = th.ravel(); Z[self.sl['th0']] = self.Tw0; Z[self.sl['th1']] = self.Tw1
        Z[self.sl['wy']] = np.outer(1 - xc, self.uw0).ravel(); Z[self.sl['wy0']] = self.uw0
        Z[self.sl['P']] = np.mean(th)
        return Z

    def solve(self, Z=None, tol=1e-11, maxit=30, verbose=False):
        Z = self.guess() if Z is None else Z.copy(); J = None
        for it in range(maxit):
            R = self.residual(Z); r = np.abs(R).max()
            if verbose: print(f'   it {it} res {r:.2e}', flush=True)
            if r < tol: break
            if J is None or it % 3 == 0: J = self.jacobian(Z, R); lu = spla.splu(J.tocsc())
            Z = Z - lu.solve(R)
        self.res = r; self.Z = Z
        return Z

    def output(self, Z, xs):
        """scaled moment variables (eq:phys) at xs (all y), cubic interpolation in x including the wall traces."""
        F = self.fields(Z); e, N = self.e, self.N
        rho_f = F['rho']
        wxc = 0.5 * (F['wxf'][1:] + F['wxf'][:-1])
        xc = (np.arange(N) + 0.5) / N
        r = (rho_f - 1) / e; ux = rho_f * wxc; uy = rho_f * F['wy']
        T = rho_f * F['th'] + e * (ux**2 + uy**2) / (D * rho_f)
        # w_x on faces is interpolated directly (more accurate than the centre average)
        xf = np.linspace(0, 1, N + 1); wxi = interp1d(xf, F['wxf'], axis=0, kind='cubic')(xs)
        ri = interp1d(xc, rho_f, axis=0, kind='cubic')(xs)
        out = {q: interp1d(xc, v, axis=0, kind='cubic')(xs) for q, v in (('rho', r), ('uy', uy), ('T', T))}
        out['ux'] = ri * wxi
        # T uses ux at centres only through eps |u|^2 (O(eps h^2) effect); recompute with the face-interpolated ux
        out['T'] = out['T'] + e * (out['ux']**2 - interp1d(xc, ux, axis=0, kind='cubic')(xs)**2) / (D * ri)
        return out


def resample(f, Ny_out):
    from kin2d_run import fourier_resample
    return fourier_resample(f, Ny_out)


if __name__ == '__main__':
    from kin2d_run import XS
    import os
    Q = ('ux', 'uy', 'T', 'rho')
    def ref(eps):
        L = [f'wall2d_kinL{l}_{eps}.json' for l in range(3)]; L = [{q: np.array(v) for q, v in json.load(open(f)).items()} for f in L if os.path.exists(f)]
        if len(L) == 3:
            out = {}
            for q in Q:
                R = np.abs(L[1][q] - L[0][q]).max() / np.abs(L[2][q] - L[1][q]).max(); Rc = min(max(R, 2.0), 8.0)
                out[q] = L[2][q] + (L[2][q] - L[1][q]) / (Rc - 1)
            return out
        return {q: (4 * L[1][q] - L[0][q]) / 3 for q in Q}
    res = {}; log = []
    def p(s): print(s, flush=True); log.append(s)
    VAR = {'local': dict(lam='local', smode='dnun'), 'ref': dict(lam='ref', smode='dnun'),
           'strain': dict(lam='local', smode='strain'), 'data': dict(lam='local', smode='data')}
    for eps in (0.05, 0.02, 0.01, 0.005):
        kin = ref(eps); res[str(eps)] = {}
        for name, kw in VAR.items():
            S = {}
            for N in (64, 128, 256):
                t = time.time(); M = NSF2D(eps, N=N, Ny=12, **kw); Z = M.solve()
                S[N] = M.output(Z, XS); p(f'eps={eps} {name} N={N}: res {M.res:.1e}, multipliers {Z[M.sl["lc"]][0]:.1e} {Z[M.sl["lc2"]][0]:.1e}, P {Z[M.sl["P"]][0]:.6f}, {time.time()-t:.0f}s')
            ext = {q: (4 * S[256][q] - S[128][q]) / 3 for q in Q}
            ext0 = {q: (4 * S[128][q] - S[64][q]) / 3 for q in Q}
            disc = {q: float(np.abs(ext[q] - ext0[q]).max()) for q in Q}
            err = {q: float(np.abs(ext[q] - kin[q]).max()) for q in Q}
            line = dict(u=max(err['ux'], err['uy']), T=err['T'], rho=err['rho'], disc=disc, err=err)
            if name == 'local':                                                # y-resolution check: Ny = 24 resampled to 12
                M2 = NSF2D(eps, N=128, Ny=24, **kw); Z2 = M2.solve(); o2 = M2.output(Z2, XS)
                line['ny_check'] = {q: float(np.abs(resample(o2[q], 12) - S[128][q]).max()) for q in Q}
                res[str(eps)]['fields'] = {q: ext[q].tolist() for q in Q}
            res[str(eps)][name] = line
            p(f'  eps={eps} nsf/{name}: u {line["u"]:.2e} T {line["T"]:.2e} rho {line["rho"]:.2e}   disc ' + ' '.join(f'{q}:{v:.1e}' for q, v in disc.items())
              + ('   Ny24 ' + ' '.join(f'{q}:{v:.1e}' for q, v in line['ny_check'].items()) if 'ny_check' in line else ''))
    json.dump(res, open('nsf2d.json', 'w'), indent=1)
    open('nsf2d.txt', 'w').write('\n'.join(log) + '\n')
