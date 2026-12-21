"""Compressible Navier-Stokes-Fourier for BGK with nu_c = rho_f (mu = eps T_f, kappa = eps (d+2)/2 T_f, Pr = 1),
written in the scaled moments (rho, u, T) of (eq:phys): the exact conservation laws of (eq:hier) with the
NSF closures
    Theta = eps A(u)/rho_f - T_f D(u_f),
    Gamma = (2/eps) [ q + (d+2)/2 eps u T_f + sigma u_f + u_f rho_f |u_f|^2/2 ] - (d+2) u,
    sigma = eps Theta - eps^2 A(u)/rho_f,   q = -eps (d+2)/2 T_f grad T_f.
1D periodic, d = 2, Fourier in x, ETDRK4 with the linearized NSF operator (acoustics + diffusion) exact per mode.
Used as baseline in the periodic test of Section 7.1 (nsf_study1d.py)."""
import numpy as np
from nl1d import ETD, D

def nsf_fluxes(eps, U, k):
    """NSF closures Theta_xx, Theta_xy, Gamma_x, Gamma_y (scaled) for 1D fields U = (rho, ux, uy, T) on a Fourier grid."""
    e = eps; dx = lambda f: np.fft.ifft(1j * k * np.fft.fft(f)).real
    rho, ux, uy, T = U.T
    rf = 1 + e * rho; ufx, ufy = e * ux / rf, e * uy / rf
    Tf = 1 + e * T / rf - e**2 * (ux**2 + uy**2) / (D * rf**2)
    Axx = (ux**2 - uy**2) / 2; Axy = ux * uy
    Thxx = e * Axx / rf - Tf * (2 - 2 / D) * dx(ufx); Thxy = e * Axy / rf - Tf * dx(ufy)
    sxx = e * Thxx - e**2 * Axx / rf; sxy = e * Thxy - e**2 * Axy / rf
    qx = -e * (D + 2) / 2 * Tf * dx(Tf); qy = 0 * qx
    kin = rf * (ufx**2 + ufy**2) / 2
    Gx = (2 / e) * (qx + sxx * ufx + sxy * ufy + ufx * kin) + (D + 2) * ux * (Tf - 1)
    Gy = (2 / e) * (qy + sxy * ufx - sxx * ufy + ufy * kin) + (D + 2) * uy * (Tf - 1)   # sigma_yy = -sigma_xx (d = 2)
    return Thxx, Thxy, Gx, Gy

def run_nsf(eps, init, tend, h, Nx=32):
    x = np.arange(Nx) / Nx; k = 2 * np.pi * np.fft.fftfreq(Nx, 1 / Nx); e = eps
    if tend == 0:
        rho, u, T = init(x); U = np.stack([rho, u[0], u[1], T], 1)
    L = np.zeros((Nx, 4, 4), complex)
    for j, kk in enumerate(k):
        ik = 1j * kk
        L[j] = [[0, -ik / e, 0, 0],
                [-ik / e, -kk**2 * (2 - 2 / D), 0, -ik / e],
                [0, 0, -kk**2, 0],
                [0, -2 * ik / (e * D), 0, -(D + 2) * kk**2 / D]]
    dx = lambda f: np.fft.ifft(1j * k * np.fft.fft(f)).real
    def rhs_full(U):
        rho, ux, uy, T = U.T
        Thxx, Thxy, Gx, Gy = nsf_fluxes(eps, U, k)
        return np.stack([-dx(ux) / e, -dx(Thxx + rho + T) / e, -dx(Thxy) / e, -dx(2 * ux + Gx) / (e * D)], 1)
    def N(Uh):
        U = np.fft.ifft(Uh, axis=0).real
        return np.fft.fft(rhs_full(U), axis=0) - np.einsum('kij,kj->ki', L, Uh)
    rho, u, T = init(x); U = np.stack([rho, u[0], u[1], T], 1)
    et = ETD(L, h, False); Uh = np.fft.fft(U, axis=0); n = int(round(tend / h))
    for _ in range(n):
        Uh = et.step(Uh, N)
    U = np.fft.ifft(Uh, axis=0).real
    a, b, gx, gy = nsf_fluxes(eps, U, k)
    return dict(x=x, rho=U[:, 0], ux=U[:, 1], uy=U[:, 2], T=U[:, 3], a=a, b=b, gx=gx, gy=gy)
