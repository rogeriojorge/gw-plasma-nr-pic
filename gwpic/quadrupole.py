"""Exact linearised vacuum field of a chirping binary in harmonic (Lorenz) gauge.

Outside the source, with Q_ij = I_ij(t - r)/r and I_ij the STF mass quadrupole,
    hbar^00 = 2 d_i d_j Q_ij,   hbar^0i = -2 d_j dQ_ij/dt,   hbar^ij = 2 d^2Q_ij/dt^2
satisfies box hbar = 0 and d_mu hbar^{mu nu} = 0 identically (G = c = 1).  The
metric perturbation is h_mn = hbar_mn - eta_mn hbar / 2.  This drives the
numerical-relativity worldtube and is the reference solution for the tests.
"""
import numpy as np
import sympy as sp


def smoothstep(x):
    """C^4 step: 0 for x<=0, 1 for x>=1."""
    return sp.Piecewise((0, x <= 0), (1, x >= 1), (x**5 * (126 - 420 * x + 540 * x**2 - 315 * x**3 + 70 * x**4), True))


class Binary:
    """Rotating mass quadrupole I_ij(u) of a circular binary with a Newtonian-like chirp.

    q0: initial quadrupole amplitude mu a^2; om0: initial orbital frequency;
    tau: chirp time (Omega = om0 (1-u/tau)^(-3/8)); ton/toff: smooth switch on/off; tend: start of switch-off.
    """

    def __init__(self, q0=1e-3, om0=0.3, tau=120.0, ton=8.0, tend=60.0, toff=8.0, incl_static=True):
        u = sp.Symbol("u", real=True)
        om = om0 * (1 - u / tau) ** sp.Rational(-3, 8)
        phase = om0 * tau * sp.Rational(8, 5) * (1 - (1 - u / tau) ** sp.Rational(5, 8))
        Q = q0 * (om / om0) ** sp.Rational(-4, 3) * smoothstep(u / ton) * (1 - smoothstep((u - tend) / toff))
        c2, s2 = sp.cos(2 * phase), sp.sin(2 * phase)
        st = sp.Rational(1, 3) if incl_static else 0
        I = sp.Matrix([[Q / 2 * c2 + Q * st / 2, Q / 2 * s2, 0], [Q / 2 * s2, -Q / 2 * c2 + Q * st / 2, 0], [0, 0, -Q * st]])
        self.derivs = [[[sp.lambdify(u, e, "numpy") for e in row] for row in sp.diff(I, u, k).tolist()] for k in range(5)]
        self.omega = sp.lambdify(u, om, "numpy")
        self.params = dict(q0=q0, om0=om0, tau=tau, ton=ton, tend=tend, toff=toff)

    def I(self, u, k):
        """k-th derivative of I_ij at retarded times u, shape (3, 3, *u.shape)."""
        u = np.asarray(u, float)
        uc = np.clip(u, -1.0, self.params["tau"] * 0.99)
        out = np.array([[np.broadcast_to(np.asarray(f(uc), float), u.shape) for f in row] for row in self.derivs[k]])
        return np.where(u < 0, 0.0, np.nan_to_num(out))


def field(binary, t, x, y, z):
    """Exact h_ab and dh_ab/dt (Cartesian, shape (4,4,*x.shape)) at time t."""
    r = np.sqrt(x**2 + y**2 + z**2)
    n = np.stack([x, y, z]) / r
    u = t - r
    I = [np.broadcast_to(binary.I(u, k), (3, 3) + r.shape) for k in range(5)]

    def parts(k):  # hbar components built from derivatives I^(k), ..., I^(k+3)
        nn = lambda A: np.einsum("ij...,i...,j...->...", A, n, n)
        nI = lambda A: np.einsum("ij...,j...->i...", A, n)
        h00 = 2 * (nn(I[k + 2]) / r + 3 * nn(I[k + 1]) / r**2 + 3 * nn(I[k]) / r**3)
        h0i = 2 * (nI(I[k + 2]) / r + nI(I[k + 1]) / r**2)
        hij = 2 * I[k + 2] / r
        h = np.zeros((4, 4) + r.shape)
        h[0, 0] = 0.5 * h00
        h[0, 1:] = h[1:, 0] = -h0i
        h[1:, 1:] = hij + 0.5 * np.eye(3)[:, :, None, None].reshape((3, 3) + (1,) * r.ndim) * h00
        return h

    return parts(0), parts(1)
