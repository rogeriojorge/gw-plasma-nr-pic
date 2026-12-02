"""Cell-index + offset vs absolute particle positions in the 2D3V EM PIC code.

Produces docs/media/pic_*.png and examples/out/pic_storage.npz:
  1. displacement fidelity of a single push vs distance of the domain from the origin
  2. two-stream instability growth rate vs domain offset (cold relativistic theory 0.3429 omega_p)
  3. energy and Gauss-law conservation of a thermal plasma
  4. cost per particle push
"""
import time, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gwpic.pic import thermal_plasma, Simulation, Grid, Particles

OUT = os.path.join(os.path.dirname(__file__), "out")
MED = os.path.join(os.path.dirname(__file__), "..", "docs", "media")
os.makedirs(OUT, exist_ok=True)
CONFIGS = [("cell", np.float32), ("abs", np.float32), ("cell", np.float64), ("abs", np.float64)]
LBL = {("cell", np.float32): "cell+offset, float32", ("abs", np.float32): "absolute, float32",
       ("cell", np.float64): "cell+offset, float64", ("abs", np.float64): "absolute, float64"}
COL = {("cell", np.float32): "C0", ("abs", np.float32): "C3", ("cell", np.float64): "C2", ("abs", np.float64): "C1"}
STY = {np.float32: "-", np.float64: "--"}


def displacement_fidelity(offsets):
    """Relative error of the displacement actually stored after one push of v dt."""
    res = {}
    rng = np.random.default_rng(1)
    for mode, dt_ in CONFIGS:
        errs = []
        for X0 in offsets:
            g, P = thermal_plasma(16, 4, 0.05, 32, 0.05, mode, dt_, X0=X0 * 0.05, seed=2)
            i0, f0 = [a.copy() for a in P.local()[0]], [a.copy() for a in P.local()[1]]
            x0 = (i0[0] + f0[0].astype(np.float64))
            v = rng.uniform(-0.1, 0.1, f0[0].size)
            P.move(v.astype(dt_), np.zeros_like(v, dtype=dt_), 0.025)
            i1, f1 = P.local()
            d = (i1[0] - i0[0] + 8) % 16 - 8 + f1[0].astype(np.float64) - f0[0].astype(np.float64)
            errs.append(np.sqrt(np.mean((d - v * 0.025 / 0.05) ** 2)) / np.sqrt(np.mean((v * 0.025 / 0.05) ** 2)))
        res[(mode, dt_)] = np.array(errs)
    return res


def growth_theory(v0=0.2, k=3.0):
    """Cold symmetric two-stream: 1 = (wb^2/g^3) [1/(w-kv)^2 + 1/(w+kv)^2], wb^2 = 1/2, g = beam Lorentz factor."""
    wb2, a = 0.5 * (1 - v0**2) ** 1.5, k * v0
    return np.roots([1, 0, -2 * a * a - 2 * wb2, 0, a**4 - 2 * wb2 * a * a]).imag.max()


GAMMA = growth_theory()


def two_stream(mode, dt_, X0cells, steps=2400, dt=0.02):
    """Two cold counter-streaming beams (+-v0), quiet start seeded with a 1e-5 displacement at k = 3."""
    v0, k = 0.2, 3.0
    nx, ny, ppc = 64, 4, 64
    dx = 2 * np.pi / k / nx
    Lx = nx * dx
    nb = nx * ny * ppc // 2
    rng = np.random.default_rng(3)
    xb = (np.arange(nb) + 0.5) * Lx / nb
    x = np.concatenate([xb + 1e-4 * np.sin(k * xb), xb - 1e-4 * np.sin(k * xb)]) % Lx
    y = rng.uniform(0, ny * dx, x.size)
    p = np.zeros((3, x.size))
    p[0, :nb], p[0, nb:] = v0, -v0
    g = Grid(nx, ny, dx, dx, dt_)
    P = Particles(g, x, y, p, -dx * dx / ppc, mode, X0cells * dx, dt_)
    s = Simulation(g, P, dt)
    amp, en = [], []
    for n in range(steps):
        s.step()
        if n % 10 == 0:
            ex = g.E[0].astype(np.float64).mean(1)
            amp.append(abs(np.fft.rfft(ex)[1]) / nx)
            d = s.diagnostics()
            en.append(d["kin"] + d["field"])
    t = np.arange(len(amp)) * 10 * dt
    amp = np.array(amp)
    # fit the clean exponential phase: from 3x the start-up level to 10% of saturation
    lo, hi = 3 * amp[(t > 1) & (t < 3)].mean(), 0.1 * amp.max()
    sel = (amp > lo) & (amp < hi) & (t > 4) & (t < t[np.argmax(amp)])
    gam = np.polyfit(t[sel], np.log(amp[sel]), 1)[0] if sel.sum() > 3 else np.nan
    return t, amp, gam, np.array(en)


def thermal(mode, dt_, X0cells, steps=2000):
    g, P = thermal_plasma(32, 32, 0.05, 16, 0.05, mode, dt_, X0=X0cells * 0.05, seed=4)
    s = Simulation(g, P, 0.025)
    d0 = s.diagnostics()
    E0 = d0["kin"] + d0["field"]
    hist = []
    t0 = time.perf_counter()
    for n in range(steps):
        s.step()
        if n % 20 == 0:
            d = s.diagnostics()
            hist.append((d["t"], (d["kin"] + d["field"]) / E0 - 1, d["gauss"]))
    cost = (time.perf_counter() - t0) / steps / P.p.shape[1]
    return np.array(hist), cost


if __name__ == "__main__":
    offsets = np.array([0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e10, 1e12, 1e14])
    fid = displacement_fidelity(offsets)
    ts_off = np.array([0, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6])
    ts = {c: [two_stream(*c, X0) for X0 in ts_off] for c in CONFIGS}
    th = {c: [thermal(*c, X0) for X0 in (0, 1e5)] for c in CONFIGS}
    np.savez(os.path.join(OUT, "pic_storage.npz"), offsets=offsets, ts_off=ts_off,
             **{f"amp_{m}_{d.__name__}": np.array([r[1] for r in ts[(m, d)]]) for m, d in CONFIGS},
             ts_t=ts[CONFIGS[0]][0][0],
             **{f"th_{m}_{d.__name__}_{k}": th[(m, d)][k][0] for m, d in CONFIGS for k in range(2)},
             **{f"fid_{m}_{d.__name__}": fid[(m, d)] for m, d in CONFIGS},
             **{f"gam_{m}_{d.__name__}": np.array([r[2] for r in ts[(m, d)]]) for m, d in CONFIGS},
             **{f"cost_{m}_{d.__name__}": np.array([r[1] for r in th[(m, d)]]) for m, d in CONFIGS})

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for c in CONFIGS:
        ax[0].loglog(np.maximum(offsets, 1), np.maximum(fid[c], 1e-17), STY[c[1]], marker="o", color=COL[c], label=LBL[c])
        ax[1].semilogx(np.maximum(ts_off, 1), np.nan_to_num([r[2] for r in ts[c]]), STY[c[1]], marker="o", color=COL[c], label=LBL[c])
    ax[0].set(xlabel="domain offset from origin  $X_0/\\Delta x$", ylabel="relative error of one push $v\\,\\Delta t$", title="Displacement actually stored ($\\geq 1$: push lost)", ylim=(1e-16, 1e2))
    ax[1].axhline(GAMMA, color="k", lw=0.8, ls=":", label=f"cold relativistic theory {GAMMA:.4f}")
    ax[1].set(xlabel="domain offset  $X_0/\\Delta x$", ylabel="growth rate $\\gamma/\\omega_p$", title="Two-stream instability", ylim=(-0.02, 0.45))
    c32, a32 = ts[("cell", np.float32)], ts[("abs", np.float32)]
    j = list(ts_off).index(3e5)
    ax[2].semilogy(c32[0][0], c32[0][1], color="k", lw=2.5, alpha=0.3, label="any storage, $X_0=0$")
    ax[2].semilogy(c32[j][0], c32[j][1], color=COL[("cell", np.float32)], label="cell+offset f32, $X_0=3\\times10^5\\Delta x$")
    ax[2].semilogy(a32[j][0], a32[j][1], color=COL[("abs", np.float32)], label="absolute f32, $X_0=3\\times10^5\\Delta x$")
    tt = c32[0][0]
    k0 = np.argmin(abs(c32[0][1] - 1e-3))
    ax[2].semilogy(tt, 0.3 * c32[0][1][k0] * np.exp(GAMMA * (tt - tt[k0])), "k:", lw=1, label=f"theory $\\propto e^{{{GAMMA:.4f}\\,\\omega_p t}}$")
    ax[2].set(xlabel="$t\\,\\omega_p$", ylabel="$|\\hat E_x(k=3)|$", title="Mode growth", ylim=(1e-9, 1))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(MED, "pic_storage.png"), dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in CONFIGS:
        for k, X0 in enumerate((0, 1e5)):
            h = th[c][k][0]
            ls = "-" if X0 == 0 else ":"
            ax[0].plot(h[:, 0], h[:, 1], ls, color=COL[c], label=f"{LBL[c]}, $X_0$={X0:.0e}")
            ax[1].semilogy(h[:, 0], np.maximum(h[:, 2], 1e-17), ls, color=COL[c])
    ax[0].set(xlabel="$t\\,\\omega_p$", ylabel="$\\Delta W / W_0$", title="Total energy, thermal plasma")
    ax[1].set(xlabel="$t\\,\\omega_p$", ylabel="max $|\\nabla\\cdot E-\\rho|$", title="Gauss law residual")
    ax[0].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(MED, "pic_conservation.png"), dpi=130)
    for c in CONFIGS:
        print(LBL[c], "growth", np.round([r[2] for r in ts[c]], 4), "ns/particle-step", np.round(np.array([r[1] for r in th[c]]) * 1e9, 1),
              "dW/W", [f"{r[0][-1, 1]:.2e}" for r in th[c]], "gauss", [f"{r[0][:, 2].max():.1e}" for r in th[c]])
