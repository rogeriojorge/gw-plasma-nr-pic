"""Nonlinear generalized-harmonic (GH) Einstein solver on a spherical shell.

The metric perturbation h_ab = g_ab - eta_ab and its time derivative P_ab are
stored as coefficients of a scalar/vector/tensor spherical-harmonic basis
(Regge-Wheeler / Martel-Poisson split in an orthonormal frame):

    h_tt, h_tr, h_rr          -> sum a_lm Y_lm                       (scalars)
    h_tA, h_rA                -> sum j_lm Y_A + k_lm X_A             (vector harmonics)
    h_AB                      -> sum K_lm d_AB Y + G_lm Y_AB + H_lm X_AB (tensor harmonics)

Field equations (vacuum, gauge source H_a = 0, constraint damping gamma0):

    g^{cd} d_c d_d g_ab = 2 g^{cd} g^{ef} (d_e g_ca d_f g_db - G_ace G_bdf)
                          + 2 gamma0 [ n_(a C_b) - g_ab n^c C_c / 2 ],   C_a = g^{bc} G_abc

Radial derivatives: 4th-order finite differences; angular derivatives: exact
(spectral) via vector/tensor harmonic synthesis.  Time stepping: RK4.  Inner
worldtube r_in is driven by an exact solution, the outer layer is a
Sommerfeld-type sponge.
"""
import numpy as np
from .sht import Sphere
from .quadrupole import field

def pm(a):
    """component-major (i, j, ...) -> point-major (..., i, j)"""
    return np.moveaxis(a, (0, 1), (-2, -1))


IU = [(a, b) for a in range(4) for b in range(a, 4)]  # 10 unique components


def d1(f, dr, ax):
    f = np.moveaxis(f, ax, 0)
    o = np.zeros_like(f)
    o[2:-2] = (f[:-4] - 8 * f[1:-3] + 8 * f[3:-1] - f[4:]) / (12 * dr)
    return np.moveaxis(o, 0, ax)


def d2(f, dr, ax):
    f = np.moveaxis(f, ax, 0)
    o = np.zeros_like(f)
    o[2:-2] = (-f[:-4] + 16 * f[1:-3] - 30 * f[2:-2] + 16 * f[3:-1] - f[4:]) / (12 * dr**2)
    return np.moveaxis(o, 0, ax)


def ko(f, dr, ax, eps):
    f = np.moveaxis(f, ax, 0)
    o = np.zeros_like(f)
    o[2:-2] = -eps / (16 * dr) * (f[:-4] - 4 * f[1:-3] + 6 * f[2:-2] - 4 * f[3:-1] + f[4:])
    return np.moveaxis(o, 0, ax)


class GHSolver:
    def __init__(self, binary, lmax=8, r_in=3.0, r_out=45.0, dr=0.1, gamma0=1.0, eps_ko=0.2, sponge=(35.0, 0.5), source=None):
        self.S = S = Sphere(lmax + 2)
        self.lmax, self.binary, self.g0, self.eko = lmax, binary, gamma0, eps_ko
        self.source = source or (lambda t, x, y, z: field(binary, t, x, y, z))
        self.dr = dr
        self.r = r_in + dr * (np.arange(int(round((r_out - r_in) / dr)) + 5) - 2)
        r = self.r[:, None, None]
        th, ph = S.th[None, :, None], S.ph[None, None, :]
        st, ct, sp_, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
        z0 = 0 * ph
        er = np.stack([st * cp, st * sp_, ct + z0])[:, 0]
        et = np.stack([ct * cp, ct * sp_, -st + z0])[:, 0]
        ep = np.stack([-sp_ + 0 * th, cp + 0 * th, z0 + 0 * th])[:, 0]
        self.Es = np.stack([er, et, ep], axis=1)          # Es[i, A] cartesian i of frame vector A
        E = np.zeros((4, 4) + er.shape[1:])
        E[0, 0] = 1
        E[1:, 1:] = self.Es
        self.E = E
        self.Ep, self.Esp = pm(E), pm(self.Es)
        self.mask = S.mask(lmax)
        self.ll = S.l[:, None] * (S.l[:, None] + 1.0)
        rs, w = sponge
        self.sig = np.where(self.r > rs, w * ((self.r - rs) / (self.r[-1] - rs)) ** 2, 0.0)[:, None, None]
        self.inner = slice(0, 3)
        self.shape = (10, len(self.r), S.L + 1, S.L + 1)

    # ---------- basis conversions ----------
    def to_sph(self, C):
        S = self.S
        s = S.syn(C[:4], "s")[0]
        vt = S.syn(C[4], "grad") + S.syn(C[5], "curl")
        vr = S.syn(C[6], "grad") + S.syn(C[7], "curl")
        T = S.syn(C[8], "tY") + S.syn(C[9], "tX")
        h = np.empty((4, 4) + s.shape[1:])
        h[0, 0], h[0, 1], h[1, 1] = s[0], s[1], s[2]
        h[0, 2:], h[1, 2:] = vt, vr
        h[2, 2], h[3, 3], h[2, 3] = s[3] + T[0], s[3] - T[0], T[1]
        for a, b in IU:
            h[b, a] = h[a, b]
        return h

    def from_sph(self, h):
        S = self.S
        C = np.empty((10,) + h.shape[2:-2] + self.shape[2:], complex)
        C[:4] = S.ana(np.stack([h[0, 0], h[0, 1], h[1, 1], 0.5 * (h[2, 2] + h[3, 3])])[None], "s")
        C[4], C[5] = S.ana(h[0, 2:], "grad"), S.ana(h[0, 2:], "curl")
        C[6], C[7] = S.ana(h[1, 2:], "grad"), S.ana(h[1, 2:], "curl")
        T = np.stack([0.5 * (h[2, 2] - h[3, 3]), h[2, 3]])
        C[8], C[9] = S.ana(T, "tY"), S.ana(T, "tX")
        return C * self.mask

    def cart(self, hs):
        return np.moveaxis(self.Ep @ pm(hs) @ self.Ep.swapaxes(-1, -2), (-2, -1), (0, 1))

    def sph(self, hc):
        return np.moveaxis(self.Ep.swapaxes(-1, -2) @ pm(hc) @ self.Ep, (-2, -1), (0, 1))

    def exact_coeffs(self, t, idx):
        r = self.r[idx][:, None, None]
        x, y, z = (r * self.Es[i, 0] for i in range(3))
        h, P = self.source(t, x, y, z)
        return self.from_sph(self.sph(h)), self.from_sph(self.sph(P))

    # ---------- right-hand side ----------
    def bc(self, t, Ch, CP):
        Ch[:, self.inner], CP[:, self.inner] = self.exact_coeffs(t, np.arange(3))
        for C in (Ch, CP):
            C[:, -2] = 3 * C[:, -3] - 3 * C[:, -4] + C[:, -5]
            C[:, -1] = 3 * C[:, -2] - 3 * C[:, -3] + C[:, -4]

    def rhs(self, t, Ch, CP, diag=False):
        S, dr, r = self.S, self.dr, self.r[:, None, None]
        hs, Ps = self.to_sph(Ch), self.to_sph(CP)
        h, P = self.cart(hs), self.cart(Ps)
        eta = np.diag([-1.0, 1, 1, 1])
        g = pm(h) + eta
        gi = np.linalg.inv(g)                                 # point-major (..., 4, 4)
        # scalar coefficients of each unique Cartesian component
        hu = np.stack([h[a, b] for a, b in IU])
        Pu = np.stack([P[a, b] for a, b in IU])
        F = S.ana(np.stack([hu, Pu])[None], "s")              # (2, 10, Nr, l, m)
        Fr = d1(F, dr, 2)
        Frr = d2(F[0], dr, 1)
        fr = S.syn(Fr, "s")[0]
        gA = S.syn(F, "grad")                                 # (2A, 2, 10, Nr, th, ph)
        grA = S.syn(Fr[0], "grad")
        dsph = np.stack([fr, gA[0] / r, gA[1] / r])           # first derivatives in the (r, th, ph) frame
        Es = self.Es
        dcart = [sum(Es[i, A] * dsph[A] for A in range(3)) for i in range(3)]
        # Hessian of h in the spherical frame, contracted with the inverse metric
        Hrr = S.syn(Frr, "s")[0]
        HrA = grA / r - gA[:, 0] / r**2
        Tt = S.syn(F[0], "tY")
        tr = S.syn(-0.5 * self.ll * F[0], "s")[0]
        Hthth = (Tt[0] + tr) / r**2 + fr[0] / r
        Hphph = (-Tt[0] + tr) / r**2 + fr[0] / r
        gs = np.moveaxis(self.Esp.swapaxes(-1, -2) @ gi[..., 1:, 1:] @ self.Esp, (-2, -1), (0, 1))
        g0s = np.moveaxis((self.Esp.swapaxes(-1, -2) @ gi[..., 1:, :1])[..., 0], -1, 0)
        lap = (gs[0, 0] * Hrr + 2 * gs[0, 1] * HrA[0] + 2 * gs[0, 2] * HrA[1]
               + gs[1, 1] * Hthth + gs[2, 2] * Hphph + 2 * gs[1, 2] * Tt[1] / r**2)
        mix = g0s[0] * dsph[0, 1] + g0s[1] * dsph[1, 1] + g0s[2] * dsph[2, 1]
        # dg[..., c, a, b] = d_c g_ab
        dg = np.empty(g.shape[:-2] + (4, 4, 4))
        dg[..., 0, :, :] = pm(P)
        for k, (a, b) in enumerate(IU):
            for i in range(3):
                dg[..., i + 1, a, b] = dg[..., i + 1, b, a] = dcart[i][0, k]
        n = dg.ndim - 3
        ax = tuple(range(n))
        Gam = 0.5 * (dg.transpose(ax + (n + 1, n, n + 2)) + dg.transpose(ax + (n + 1, n + 2, n)) - dg)  # Gamma_cab
        sh = g.shape[:-2]
        Cc = (Gam.reshape(sh + (4, 16)) @ gi.reshape(sh + (16, 1)))[..., 0]
        Y = (dg.reshape(sh + (4, 16)).swapaxes(-1, -2) @ gi).reshape(sh + (4, 4, 4))     # [c, a, f]
        Y = Y.transpose(ax + (n + 1, n, n + 2)).reshape(sh + (4, 16))                     # [a, (c f)]
        Z = (gi @ dg.swapaxes(-3, -2).reshape(sh + (4, 16))).reshape(sh + (16, 4))       # [(c f), b]
        Q = Y @ Z
        W = gi[..., None, :, :] @ Gam @ gi[..., None, :, :]                               # [a, d, f]
        Q -= W.reshape(sh + (4, 16)) @ Gam.reshape(sh + (4, 16)).swapaxes(-1, -2)
        alpha = 1.0 / np.sqrt(-gi[..., 0, 0])
        nvec = np.zeros(sh + (4,))
        nvec[..., 0] = -alpha
        nC = -alpha * (gi[..., :, 0] * Cc).sum(-1)
        D = 0.5 * (nvec[..., :, None] * Cc[..., None, :] + Cc[..., :, None] * nvec[..., None, :]) - 0.5 * g * nC[..., None, None]
        src = np.moveaxis((2 * Q + 2 * self.g0 * D) / gi[..., :1, :1], (-2, -1), (0, 1))
        dtP = np.empty_like(P)
        for k, (a, b) in enumerate(IU):
            dtP[a, b] = dtP[b, a] = src[a, b] - (lap[k] + 2 * mix[k]) / gi[..., 0, 0]
        Cc = np.moveaxis(Cc, -1, 0)
        Rh = CP.copy()
        RP = self.from_sph(self.sph(dtP))
        RP -= self.sig[None] * (CP + d1(Ch, dr, 1) + Ch / r[None])
        Rh += ko(Ch, dr, 1, self.eko)
        RP += ko(CP, dr, 1, self.eko)
        Rh[:, :3] = RP[:, :3] = 0
        if diag:
            return Rh, RP, Cc
        return Rh, RP

    # ---------- evolution ----------
    def initial(self, t=0.0):
        Ch = np.zeros(self.shape, complex)
        CP = np.zeros(self.shape, complex)
        n = len(self.r)
        for i0 in range(0, n, 64):
            idx = np.arange(i0, min(i0 + 64, n))
            Ch[:, idx], CP[:, idx] = self.exact_coeffs(t, idx)
        return Ch, CP

    def step(self, t, Ch, CP, dt):
        def f(tt, a, b):
            a, b = a.copy(), b.copy()
            self.bc(tt, a, b)
            return self.rhs(tt, a, b)
        k1 = f(t, Ch, CP)
        k2 = f(t + dt / 2, Ch + dt / 2 * k1[0], CP + dt / 2 * k1[1])
        k3 = f(t + dt / 2, Ch + dt / 2 * k2[0], CP + dt / 2 * k2[1])
        k4 = f(t + dt, Ch + dt * k3[0], CP + dt * k3[1])
        Ch = Ch + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        CP = CP + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        self.bc(t + dt, Ch, CP)
        return Ch, CP
