import numpy as np
import pytest
from gwpic.sht import Sphere, evaluate
from gwpic.quadrupole import Binary, field
from gwpic.pic import thermal_plasma, Simulation
from gwpic.coupling import envelope

LMIN = {"s": 0, "grad": 1, "curl": 1, "tY": 2, "tX": 2}


@pytest.mark.parametrize("kind", list(LMIN))
def test_harmonic_round_trip(kind):
    S = Sphere(10)
    rng = np.random.default_rng(0)
    c = (rng.normal(size=(3, 11, 11)) + 1j * rng.normal(size=(3, 11, 11))) * S.mask(10)
    c[..., 0] = c[..., 0].real
    c[:, : LMIN[kind]] = 0
    g = S.syn(c, kind)
    assert np.abs(S.ana(g, kind) - c).max() < 1e-12
    assert np.abs(evaluate(c, 10, S.th, S.ph, kind) - g).max() < 1e-10


def test_even_odd_orthogonal():
    S = Sphere(8)
    c = np.ones((9, 9), complex) * S.mask(8)
    assert np.abs(S.ana(S.syn(c, "grad"), "curl")).max() < 1e-12
    assert np.abs(S.ana(S.syn(c, "tY"), "tX")).max() < 1e-12


def test_quadrupole_field_is_vacuum_harmonic_solution():
    b = Binary(q0=1.0, om0=0.3)
    p, t, e = np.array([3.1, -2.2, 1.7]), 14.0, 1e-3
    H = lambda t, p: field(b, t, *[np.array([v]) for v in p])[0][..., 0]
    h0 = H(t, p)
    lap = sum((H(t, p + e * np.eye(3)[i]) - 2 * h0 + H(t, p - e * np.eye(3)[i])) / e**2 for i in range(3))
    htt = (H(t + e, p) - 2 * h0 + H(t - e, p)) / e**2
    assert np.abs(lap - htt).max() < 1e-6 * np.abs(htt).max()
    eta = np.diag([-1.0, 1, 1, 1])
    hb = lambda t, p: eta @ (H(t, p) - 0.5 * eta * np.trace(eta @ H(t, p))) @ eta
    div = (hb(t + e, p) - hb(t - e, p))[0] / (2 * e) + sum((hb(t, p + e * np.eye(3)[i]) - hb(t, p - e * np.eye(3)[i]))[i + 1] / (2 * e) for i in range(3))
    assert np.abs(div).max() < 1e-6


@pytest.mark.parametrize("mode", ["cell", "abs"])
def test_pic_charge_conservation_and_storage_equivalence(mode):
    out = {}
    for m in ("cell", mode):
        g, P = thermal_plasma(16, 16, 0.05, 8, 0.05, m, np.float64, seed=1)
        s = Simulation(g, P, 0.025)
        for _ in range(50):
            s.step()
        d = s.diagnostics()
        assert d["gauss"] < 1e-12
        out[m] = d["kin"] + d["field"]
    assert abs(out["cell"] - out[mode]) < 1e-9 * out["cell"]


def test_gw_conversion_matches_cold_plasma_theory():
    import examples.gw_plasma_1d as m
    m.NX, m.XB = 500, 22.0
    env, T, _ = m.run(h0=1e-3)
    x = np.arange(m.NX) * m.DX
    sel = (x > 13) & (x < 15)
    for k, mode in ((1, "X"), (2, "O")):
        th = envelope(x[sel] - m.XA - 0.4, 1e-3, m.B0, m.W, 1.0, m.B0, mode)
        assert np.abs(env[k][sel] - th).max() < 0.1 * th.max()


def test_gh_rhs_matches_exact_second_time_derivative():
    """GH right-hand side on the exact field = d^2h/dt^2 up to O(h^2) and truncation; constraints ~ 0."""
    from gwpic.gh import GHSolver
    s = GHSolver(Binary(q0=1e-4, om0=0.3), lmax=6, r_in=3.0, r_out=12.0, dr=0.1, eps_ko=0.0, sponge=(100, 0))
    t, e = 20.0, 1e-3
    Ch, CP = s.initial(t)
    _, RP, Cc = s.rhs(t, Ch, CP, diag=True)
    ex = (s.initial(t + e)[1] - s.initial(t - e)[1]) / (2 * e)
    i = slice(10, -10)
    assert np.abs(RP[:, i] - ex[:, i]).max() < 1e-4 * np.abs(ex[:, i]).max()
    assert np.abs(Cc[:, i]).max() < 1e-5 * np.abs(CP).max()
