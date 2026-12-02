"""2D GW -> EM conversion: a plane GW crosses a magnetised disk, with and without plasma.

Disk radius 6 c/wp, B0 = 0.5 (wc = 0.5 wp) along z inside the disk, GW w = 1.5 wp,
h_plus = h_cross = 1e-3 in quadrature.  Warm (v_th = 0.02 c) plasma, 32 particles per cell,
one binomial pass on the current.  O-mode (E_z) and X-mode (B_z: electromagnetic only, unlike E_y) frames are
written to examples/out/gw_plasma_2d.npz for the movie.
"""
import os
import numpy as np
from gwpic.pic import Grid, Particles, Simulation
from gwpic.coupling import plane_wave, ramp

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)
NX, NY, DX, DT = 400, 240, 0.1, 0.05
XC, YC, R, B0, W, H0 = 16.0, 12.0, 6.0, 0.5, 1.5, 1e-3


def disk(x, y):
    return 1 - ramp(np.hypot(x - XC, y - YC) - R + 0.5, 1.0)


def run(plasma, ppc=32, every=10):
    g = Grid(NX, NY, DX, DX)
    rng = np.random.default_rng(7)
    if plasma:
        N = int((2 * R + 2) ** 2 / DX**2 * ppc)          # ppc per cell over the bounding box
        x = XC + rng.uniform(-R - 1, R + 1, N)
        y = YC + rng.uniform(-R - 1, R + 1, N)
        keep = rng.uniform(0, 1, x.size) < disk(x, y)
        x, y = x[keep], y[keep]
        p = rng.normal(0, 0.02, (3, x.size))
        q = -DX * DX / ppc
    else:
        x, y, p, q = np.array([1.0]), np.array([1.0]), np.zeros((3, 1)), 0.0
    P = Particles(g, x, y, p, q)
    Bext = lambda xx, yy: (0.0 * xx, 0.0 * xx, B0 * disk(xx, yy))
    s = Simulation(g, P, DT, gw=plane_wave(H0, H0, W, 4.0), Bext=Bext, smooth=1)
    frames = []
    for n in range(int(38.0 / DT)):
        s.step()
        if n % every == 0:
            frames.append((s.t, g.B[2].astype(np.float32).copy(), g.E[2].astype(np.float32).copy()))
    return frames


if __name__ == "__main__":
    fp = run(True)
    fv = run(False)
    np.savez_compressed(os.path.join(OUT, "gw_plasma_2d.npz"), t=np.array([f[0] for f in fp]),
                        Bz_p=np.array([f[1] for f in fp]), Ez_p=np.array([f[2] for f in fp]),
                        Bz_v=np.array([f[1] for f in fv]), Ez_v=np.array([f[2] for f in fv]),
                        params=np.array([NX, NY, DX, XC, YC, R, B0, W, H0]))
    print("done")
