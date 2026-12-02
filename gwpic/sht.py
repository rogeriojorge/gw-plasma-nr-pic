"""Scalar, vector and tensor spherical harmonics on a Gauss-Legendre x Fourier grid.

Every basis element has the form  B_c(theta) * exp(i m phi)  per orthonormal
component c, so synthesis is a Legendre sum followed by an inverse real FFT and
analysis is an FFT followed by a quadrature projection.  Fields are real, so
only m >= 0 is stored (coefficients of m < 0 follow from reality).

Bases (orthonormal frame on the unit sphere, D_A = covariant derivative):
  scalar  Y_lm
  vector  Y_A = D_A Y          (even, "gradient", Psi_lm)
          X_A = -eps_A^B D_B Y (odd,  "curl",     Phi_lm)
  tensor  Y_AB = D_A D_B Y + l(l+1)/2 delta_AB Y  (even, trace-free)
          X_AB = -(eps_A^C D_B + eps_B^C D_A) D_C Y / 2  (odd, trace-free)
A trace-free symmetric 2-tensor is stored by its (thth, thph) components.
"""
import numpy as np
from scipy.special import lpmv, gammaln


def basis(L, th):
    """Tables B[kind][c, l, m, theta] of the theta-dependence of every basis element (times e^{im phi})."""
    s, c = np.sin(th), np.cos(th)
    l = np.arange(L + 2)[:, None, None]
    m = np.arange(L + 1)[None, :, None]
    ok = m <= l
    # normalised associated Legendre lam_lm(theta) incl. Condon-Shortley phase
    with np.errstate(all="ignore"):
        P = np.where(ok, lpmv(m, l, c), 0.0)
        norm = np.where(ok, np.exp(0.5 * (np.log((2 * l + 1) / (4 * np.pi)) + gammaln(l - m + 1) - gammaln(l + m + 1))), 0.0)
    lam = P * norm
    lam1 = np.zeros_like(lam)                      # d lam / d theta
    lm1 = np.concatenate([np.zeros_like(lam[:1]), lam[:-1]])   # lam_{l-1,m}
    ratio = np.sqrt(np.clip((2 * l + 1) * (l - m) / ((2 * l - 1) * np.maximum(l + m, 1)), 0, None))
    with np.errstate(all="ignore"):
        # (unnormalised) dP_l^m/dtheta = (l x P_l^m - (l+m) P_{l-1}^m) / sin
        lam1 = np.where(ok, (l * c * lam - (l + m) * ratio * lm1) / s, 0.0)
        lam1 = np.nan_to_num(lam1)
    lam, lam1 = lam[:-1], lam1[:-1]
    l, ok = l[:-1], ok[:-1]
    cot = c / s
    lam2 = -cot * lam1 - (l * (l + 1) - m**2 / s**2) * lam
    im = 1j * m
    a = 0.5 * (lam2 - (-(m**2) * lam / s**2 + cot * lam1))     # (D_thth - D_phph)/2 Y
    b = im * (lam1 - cot * lam) / s                          # D_thph Y
    return {
        "s": lam[None] + 0j,
        "grad": np.stack([lam1 + 0j, im * lam / s]),
        "curl": np.stack([-im * lam / s, lam1 + 0j]),
        "tY": np.stack([a, b]),
        "tX": np.stack([-b, a]),
    }


class Sphere:
    def __init__(self, L, ntheta=None, nphi=None):
        self.L = L
        self.nth = ntheta or (3 * L) // 2 + 2
        self.nph = nphi or 3 * L + 2
        x, w = np.polynomial.legendre.leggauss(self.nth)
        self.th = np.arccos(x)
        self.ph = 2 * np.pi * np.arange(self.nph) / self.nph
        self.w = w * 2 * np.pi / self.nph            # quadrature weight per grid point (with FFT sum)
        self.basis = basis(L, self.th)
        self.l = np.arange(L + 1)
        self.norm = {k: self._norm(v) for k, v in self.basis.items()}
        wq = self.w * self.nph / (2 * np.pi)
        self.Bs = {k: np.ascontiguousarray(np.moveaxis(v, 2, 0).transpose(0, 2, 1, 3).reshape(L + 1, L + 1, -1)) for k, v in self.basis.items()}
        self.Ba = {k: np.ascontiguousarray((np.moveaxis(v, 2, 0) * wq).conj().reshape(L + 1, -1, L + 1, self.nth).transpose(0, 1, 3, 2).reshape(L + 1, -1, L + 1)) for k, v in self.basis.items()}

    def _norm(self, B):
        # int |B|^2 dOmega summed over components; for m>0 the phi integral is 2 pi as for m=0
        n = np.einsum("clmt,t->lm", np.abs(B) ** 2, self.w * self.nph / (2 * np.pi)) * 2 * np.pi
        return np.where(n > 1e-12, n, np.inf)

    # ---- transforms (leading axes are batch axes) ----
    def syn(self, coef, kind="s"):
        """coef[..., l, m] -> grid components [c, ..., th, ph]."""
        B = self.Bs[kind]                                   # (m, l, c*t)
        lead = coef.shape[:-2]
        a = np.moveaxis(coef.reshape(-1, *coef.shape[-2:]), 2, 0)  # (m, N, l)
        F = (a @ B).reshape(self.L + 1, -1, B.shape[-1] // self.nth, self.nth)  # (m, N, c, t)
        F = np.moveaxis(F, (0, 2), (-1, 0)).reshape(-1, *lead, self.nth, self.L + 1)
        return np.fft.irfft(F, n=self.nph, axis=-1) * self.nph

    def ana(self, f, kind="s"):
        """grid components f[c, ..., th, ph] -> coef[..., l, m]."""
        B = self.Ba[kind]                                   # (m, c*t, l)
        F = np.fft.rfft(f, axis=-1)[..., : self.L + 1] * (2 * np.pi / self.nph)
        nc, lead = F.shape[0], F.shape[1:-2]
        F = np.moveaxis(F.reshape(nc, -1, self.nth, self.L + 1), (0, 3), (2, 0)).reshape(self.L + 1, -1, nc * self.nth)
        out = np.moveaxis(F @ B, 0, -1)                     # (N, l, m)
        return out.reshape(*lead, self.L + 1, self.L + 1) / self.norm[kind]

    def mask(self, lmax):
        return (self.l[:, None] <= lmax) & (self.l[None, :] <= self.l[:, None])


def evaluate(coef, L, th, ph, kind="s"):
    """Synthesise coef[..., l, m] (m >= 0, real field) at arbitrary angles th[nt], ph[np]."""
    B = basis(L, np.asarray(th, float))[kind]                     # (c, l, m, t)
    F = np.einsum("...lm,clmt->c...tm", coef, B)
    e = np.exp(1j * np.arange(L + 1)[:, None] * np.asarray(ph)[None, :])
    e[1:] *= 2
    return np.real(np.einsum("c...tm,mp->c...tp", F, e))
