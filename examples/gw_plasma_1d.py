"""GW -> EM conversion in a magnetised plasma slab, simulated with the 2D3V PIC code.

A plus+cross plane GW (w = 3 wp) enters a plasma slab threaded by B0 = 1.5 (wc = 1.5 wp)
perpendicular to its direction.  The X-mode (E_y, driven by h_plus) and O-mode
(E_z, driven by h_cross) envelopes are compared with cold-plasma theory, the vacuum
Gertsenshtein law, linearity in h, and the two position storages at a large offset.
Writes examples/out/gw_plasma_1d.npz and docs/media/gw_plasma_1d.png.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gwpic.pic import Grid, Particles, Simulation
from gwpic.coupling import envelope, plane_wave, ramp, indices, group_velocity

OUT = os.path.join(os.path.dirname(__file__), "out")
MED = os.path.join(os.path.dirname(__file__), "..", "docs", "media")
os.makedirs(OUT, exist_ok=True)
W, B0, NX, DX, DT = 3.0, 1.5, 1600, 0.05, 0.025
XA, XB = 8.0, 78.0
RAMP = 6.0


def slab(x):
    return ramp(x - XA, 1.0) * (1 - ramp(x - XB + 1.0, 1.0))


def run(h0=1e-3, plasma=True, mode="cell", dtype=np.float64, X0cells=0.0, frames=False, ppc=16):
    g = Grid(NX, 1, DX, DX, dtype)
    rng = np.random.default_rng(5)
    if plasma:
        n_cells = int((XB - XA) / DX)
        x = XA + rng.uniform(0, n_cells * DX, n_cells * ppc)
        y = rng.uniform(0, DX, x.size)
        p = rng.normal(0, 0.005, (3, x.size))
    else:
        x = y = np.array([1.0])
        p = np.zeros((3, 1))
    P = Particles(g, x, y, p, -(DX * DX) / ppc * (1.0 if plasma else 0.0), mode, X0cells * DX, dtype)
    Bext = lambda xx, yy: (0 * xx, 0 * xx, B0 * slab(np.asarray(xx) % (NX * DX)))
    s = Simulation(g, P, DT, gw=plane_wave(h0, h0, W, RAMP), Bext=Bext)
    nsteps = int((XB + 1.0) / DT)
    period = int(round(2 * np.pi / W / DT))
    env = np.zeros((3, NX))
    snaps = []
    for n in range(nsteps):
        s.step()
        if n >= nsteps - period:
            for k in range(3):
                env[k] = np.maximum(env[k], np.abs(g.E[k][:, 0].astype(np.float64)))
        if frames and n % 25 == 0:
            snaps.append((s.t, g.E[1][:, 0].astype(np.float64).copy(), g.E[2][:, 0].astype(np.float64).copy()))
    return env, s.t, snaps


def figure(res, T):
    x = np.arange(NX) * DX
    nO, nX = indices(W, 1.0, B0)
    z = np.clip(x - XA - 0.5, 0, None)            # the slab edge ramps over [XA, XA + 1]
    valid = (x > XA + 1) & (x < T - RAMP - 1) & (x < XB - 1)
    tau = T - XA - 0.5 - RAMP / 2                  # time since the GW (mid-ramp) entered the plasma
    th = {m: envelope(z, 1e-3, B0, W, 1.0, B0, m, tau=tau) for m in "XO"}
    vac = envelope(z, 1e-3, B0, W, 0.0, 0.0, "O")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].plot(x, res["vac"][1], color="0.5", label="PIC vacuum, $E_y$")
    ax[0].plot(x[valid], vac[valid], "k--", lw=1, label="Gertsenshtein $\\frac{1}{2}h_0B_0\\omega z$")
    ax[0].plot(x, res["pla"][1], "C3", label="PIC plasma, X-mode $E_y$")
    ax[0].plot(x, res["pla"][2], "C0", label="PIC plasma, O-mode $E_z$")
    ax[0].plot(x[valid], th["X"][valid], "C3:", lw=2, label=f"cold theory X ($n_X$={nX:.3f}, $v_g$={group_velocity(W, 1.0, B0, 'X'):.2f})")
    ax[0].plot(x[valid], th["O"][valid], "C0:", lw=2, label=f"cold theory O ($n_O$={nO:.3f}, $v_g$={group_velocity(W, 1.0, B0, 'O'):.2f})")
    ax[0].set(xlabel="$x\\;[c/\\omega_p]$", ylabel="converted $|E|$ envelope", title="GW$\\to$EM conversion, $\\omega=3\\omega_p$, $\\omega_c=1.5\\omega_p$, $h_0=10^{-3}$", ylim=(0, 0.09))
    ax[0].axvspan(0, XA, color="0.9")
    for key, h0, c in (("lin0.01", 1e-2, "C1"), ("pla", 1e-3, "k"), ("lin0.0001", 1e-4, "C2")):
        ax[1].plot(x, res[key][2] / h0, c, lw=1, label=f"$h_0$={h0:g}" + (" (f64)" if key == "pla" else " (f32 cell+offset)"))
    ax[1].plot(x[valid], th["O"][valid] / 1e-3, "k:", lw=2, label="theory")
    ax[1].set(xlabel="$x\\;[c/\\omega_p]$", ylabel="$|E_z|/h_0$", title="Linearity in the strain (O-mode)")
    ax[2].plot(x, res["off_cell"][1], "C0", label="cell+offset f32, $X_0=Y_0=10^6\\Delta x$")
    ax[2].plot(x, res["off_abs"][1], "C3", label="absolute f32, $X_0=Y_0=10^6\\Delta x$")
    ax[2].plot(x[valid], th["X"][valid], "k:", lw=2, label="cold plasma theory")
    ax[2].plot(x[valid], vac[valid], "k--", lw=1, label="vacuum (no plasma response)")
    ax[2].set(xlabel="$x\\;[c/\\omega_p]$", ylabel="X-mode $|E_y|$", title="Same run far from the origin (float32)", ylim=(0, 0.16))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(MED, "gw_plasma_1d.png"), dpi=130)
    for k, v in res.items():
        print(k, "max Ey", v[1][valid].max(), "max Ez", v[2][valid].max())
    print("theory max X", th["X"][valid].max(), "O", th["O"][valid].max())



if __name__ == "__main__" and sys.argv[1:] == ["plot"]:
    d = np.load(os.path.join(OUT, "gw_plasma_1d.npz"))
    figure({k: d[k] for k in d.files if k in ("vac", "pla", "lin0.01", "lin0.0001", "off_cell", "off_abs")}, float(d["T"]))
elif __name__ == "__main__":
    x = np.arange(NX) * DX
    res = {}
    res["vac"], T, _ = run(plasma=False)
    res["pla"], _, snaps = run(frames=True)
    for h0 in (1e-2, 1e-4):
        res[f"lin{h0:g}"], _, _ = run(h0=h0, dtype=np.float32)
    res["off_cell"], _, _ = run(mode="cell", dtype=np.float32, X0cells=1e6)
    res["off_abs"], _, _ = run(mode="abs", dtype=np.float32, X0cells=1e6)
    np.savez(os.path.join(OUT, "gw_plasma_1d.npz"), x=x, T=T, **res,
             snap_t=np.array([s[0] for s in snaps]), snap_Ey=np.array([s[1] for s in snaps]), snap_Ez=np.array([s[2] for s in snaps]))
    figure(res, T)
