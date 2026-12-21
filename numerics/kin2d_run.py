"""helpers: solve the 2D kinetic wall problem and sample in the bulk."""
import numpy as np, time
from scipy.interpolate import interp1d
from nlwall2d import BGK2D, build_J0, solve_nk2, solve_nk3
XS = np.linspace(0.25, 0.75, 11)

def fourier_resample(f, Ny_out):
    """f: (..., Ny) periodic samples -> Ny_out samples (trigonometric interpolation)."""
    Ny = f.shape[-1]; fh = np.fft.fft(f, axis=-1); k = np.fft.fftfreq(Ny, 1 / Ny)
    y = np.arange(Ny_out) / Ny_out
    E = np.exp(2j * np.pi * np.outer(k, y))
    if Ny % 2 == 0:                                   # Nyquist: use cos
        E[Ny // 2] = np.cos(np.pi * Ny * y)
    return (fh @ E).real / Ny

def guess_from(rr):
    def f(q):
        xg = rr['xf'] if q == 'ux' else rr['xc']
        return lambda X, Y: fourier_resample(interp1d(xg, rr[q], axis=0, kind='cubic', fill_value='extrapolate')(X[:, 0]), X.shape[1])
    return {q: f(q) for q in ('rho', 'ux', 'uy', 'T')}

def kinetic(eps, walls, rr, grid=(1.2, 0.01), Ny=12, nh=12, ny=12, maxit=6, verbose=False, batch=64):
    t = time.time(); B0, M, tb = build_J0(eps, grid, Ny, nh, ny, batch=batch)
    B = BGK2D(eps, walls, grid=grid, Ny=Ny, nh=nh, ny=ny)
    r = solve_nk3(B, M, tb, B.guess(guess_from(rr)), maxit=maxit, tol=1e-9, verbose=verbose)
    out = {q: fourier_resample(interp1d(r['x'], r[q], axis=0, kind='cubic')(XS), 12) for q in ('rho', 'ux', 'uy', 'T')}
    out['res'] = B.res; out['time'] = time.time() - t; out['n'] = B.n; out['lam'] = B.lam
    return out
