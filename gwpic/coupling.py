"""Gravitational-wave -> electromagnetic conversion in a magnetised plasma.

A plane GW (frequency w, strain h0) crossing a cold plasma (plasma frequency wp,
cyclotron frequency wc = B0) with the field B0 perpendicular to the GW
direction drives, through J_gw = -curl(h.B), an electromagnetic wave with
    E = n_hat x (h.B_perp),
so the polarisation component of h that is "+" with respect to B_perp drives
the X-mode (E perp B0) and the "x" component drives the O-mode (E || B0).
For a wave entering the plasma at z = 0 the driven field is
    E(z, t) = A sin(w(t - z)) - 2A/(1+n) sin(w t - k z),   A = h0 B0 / (1 - n^2),   k = n w
with n_O^2 = 1 - X and n_X^2 = 1 - X(1 - X)/(1 - X - Y^2), X = wp^2/w^2, Y = wc/w.
(the free wave's amplitude follows from continuity of E and B at the edge; it
travels at the group velocity, so it fills the slab only after a delay).  For
n -> 1 the envelope ~ 2A |sin(dk z / 2)|, dk = w (1 - n), reduces to the vacuum
Gertsenshtein law h0 B0 w z / 2 when dk z << 1 and saturates beyond the
coherence length pi/dk.
"""
import numpy as np


def indices(w, wp, wc):
    """Cold-plasma refractive indices (O, X) for propagation perpendicular to B0; nan if evanescent."""
    X, Y = (wp / w) ** 2, wc / w
    with np.errstate(invalid="ignore", divide="ignore"):
        nO = np.sqrt(1 - X)
        nX = np.sqrt(1 - X * (1 - X) / (1 - X - Y**2))
    return nO, nX


def group_velocity(w, wp, wc, mode, dw=1e-5):
    k = lambda ww: ww * indices(ww, wp, wc)[0 if mode == "O" else 1]
    return 2 * dw / (k(w + dw) - k(w - dw))


def envelope(z, h0, B0, w, wp, wc, mode, tau=None):
    """Amplitude of the converted E field after a path z in the plasma (cold, magnetised).

    Driven part A e^{-i w z} plus the free plasma wave -2A/(1+n) e^{-i n w z} launched at the
    vacuum-plasma edge (continuity of E and B).  With tau (time since the GW front entered the
    plasma) the free wave is present only where z < v_g tau.
    """
    if wp == 0:
        return 0.5 * h0 * B0 * w * z
    n = indices(w, wp, wc)[0 if mode == "O" else 1]
    A = h0 * B0 / (1 - n**2)
    free = -2 * A / (1 + n) * np.exp(-1j * w * (n - 1) * z)
    if tau is not None:
        free = free * (z < group_velocity(w, wp, wc, mode) * tau)
    return np.abs(A + free)


def ramp(s, width):
    s = np.clip(s / width, 0, 1)
    return s**3 * (10 - 15 * s + 6 * s**2)


def plane_wave(h0p, h0c, w, ramp_len):
    """Plus/cross plane wave along +x switched on smoothly at the front x = t."""
    env = lambda u: ramp(u, ramp_len)
    denv = lambda u: np.where((u > 0) & (u < ramp_len), 30 * (u / ramp_len) ** 2 * (1 - u / ramp_len) ** 2 / ramp_len, 0.0)
    f = lambda a, ph: (lambda t, x: a * env(t - x) * np.sin(w * (t - x) + ph))
    df = lambda a, ph: (lambda t, x: a * (denv(t - x) * np.sin(w * (t - x) + ph) + env(t - x) * w * np.cos(w * (t - x) + ph)))
    return dict(hp=f(h0p, 0.0), hc=f(h0c, np.pi / 2), dhp=df(h0p, 0.0), dhc=df(h0c, np.pi / 2))


def sky_power(ap, ac, theta, phi, bhat, ell, w, wp, wc):
    """Time-averaged converted EM intensity per unit B0^2 for every sky direction.

    ap, ac: amplitudes of h_plus and h_cross (in quadrature, as for a circular binary)
    in the (theta_hat, phi_hat) basis; bhat: unit vector of the uniform field;
    ell: path length through the plasma.  Returns (I_X, I_O) for the two plasma modes.
    """
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    n = np.stack([st * cp, st * sp, ct])
    eth = np.stack([ct * cp, ct * sp, -st])
    eph = np.stack([-sp, cp, 0 * ct])
    b = np.asarray(bhat, float).reshape((3,) + (1,) * theta.ndim)
    bperp = b - n * np.sum(n * b, 0)
    Bp2 = np.sum(bperp**2, 0)
    psi = np.arctan2(np.sum(bperp * eph, 0), np.sum(bperp * eth, 0))
    c2, s2 = np.cos(2 * psi) ** 2, np.sin(2 * psi) ** 2
    gX = np.nan_to_num(envelope(ell, 1.0, 1.0, w, wp, wc, "X")) ** 2   # 0 if the mode is evanescent
    gO = np.nan_to_num(envelope(ell, 1.0, 1.0, w, wp, wc, "O")) ** 2
    IX = gX * Bp2 * 0.5 * (ap**2 * c2 + ac**2 * s2)   # "+" w.r.t. B_perp -> X-mode (E perp B0)
    IO = gO * Bp2 * 0.5 * (ap**2 * s2 + ac**2 * c2)   # "x" w.r.t. B_perp -> O-mode (E || B0)
    return IX, IO
