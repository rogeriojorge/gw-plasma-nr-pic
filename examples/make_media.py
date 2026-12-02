"""Figures and movies for the README from the npz files in examples/out.

    python examples/make_media.py [nr|pattern|movie1d|movie2d|movie3d|sky|precision|all]
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import TwoSlopeNorm
from gwpic.sht import evaluate
from gwpic.quadrupole import field
from gwpic.coupling import envelope, sky_power, indices
from examples.nr_binary import binary

HERE = os.path.dirname(__file__)
OUT, MED = os.path.join(HERE, "out"), os.path.join(HERE, "..", "docs", "media")
os.makedirs(MED, exist_ok=True)
plt.rcParams.update({"font.size": 10})


def save(fig, frame, n, name, fps=15, gif_dpi=60, mp4_dpi=110, gif_every=2):
    """mp4 with every frame; a lighter GIF (every gif_every-th frame) for inline display on GitHub."""
    animation.FuncAnimation(fig, frame, frames=n).save(os.path.join(MED, name + ".mp4"), writer=animation.FFMpegWriter(fps=fps, bitrate=1800), dpi=mp4_dpi)
    animation.FuncAnimation(fig, frame, frames=range(0, n, gif_every)).save(os.path.join(MED, name + ".gif"), writer=animation.PillowWriter(fps=fps / gif_every), dpi=gif_dpi)


def strain(C, L, th, ph):
    """h_plus = (h_thth - h_phph)/2 and h_cross = h_thph from the tensor-harmonic coefficients (G, H)."""
    T = evaluate(C[..., 8, :, :, :] if C.ndim > 4 else C[8], L, th, ph, "tY") + evaluate(C[..., 9, :, :, :] if C.ndim > 4 else C[9], L, th, ph, "tX")
    return T[0], T[1]


def exact_strain(t, r, th, ph):
    b = binary()
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    x, y, z = r * np.sin(TH) * np.cos(PH), r * np.sin(TH) * np.sin(PH), r * np.cos(TH) + 0 * PH
    h, _ = field(b, t, x, y, z)
    et = np.stack([np.cos(TH) * np.cos(PH), np.cos(TH) * np.sin(PH), -np.sin(TH)])
    ep = np.stack([-np.sin(PH), np.cos(PH), 0 * PH])
    hs = h[1:, 1:]
    proj = lambda a, b_: np.einsum("i...,ij...,j...->...", a, hs, b_)
    return 0.5 * (proj(et, et) - proj(ep, ep)), proj(et, ep)


# ---------------------------------------------------------------- NR
def fig_nr():
    cv = np.load(os.path.join(OUT, "nr_convergence.npz"))
    pr = np.load(os.path.join(OUT, "nr_production.npz"))
    L = int(pr["L"])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for dr, c in zip((0.4, 0.2, 0.1), ("C3", "C1", "C2")):
        d = cv[f"dr{dr:g}"]
        ax[0].semilogy(d[:, 0], d[:, 1], color=c, label=f"$\\Delta r$={dr}: $\\|h-h_{{exact}}\\|$")
        ax[0].semilogy(d[:, 0], d[:, 2], ":", color=c, label=f"$\\Delta r$={dr}: $\\|C_a\\|$")
    d4, d2, d1 = cv["dr0.4"], cv["dr0.2"], cv["dr0.1"]
    sel = d4[:, 3] > 0.1 * d4[:, 3].max()
    order = np.log2(d4[sel, 1] / d2[sel, 1]).mean(), np.log2(d2[sel, 1] / d1[sel, 1]).mean()
    ax[0].set(ylim=(1e-14, 3e-9), xlabel="$t\\;[M]$", ylabel="RMS over $4<r<20$ ($q_0=10^{-5}$)", title=f"Convergence to the exact solution (orders {order[0]:.1f}, {order[1]:.1f})")
    ax[0].legend(fontsize=7, ncol=2)
    # waveform at r_ext, face-on (theta ~ 0) and edge-on (theta = pi/2)
    t, W, rext = pr["wave_t"], pr["wave"], float(pr["rext"])
    for k, (th, lab) in enumerate(((0.05, "face-on $\\theta=0$"), (np.pi / 2, "edge-on $\\theta=\\pi/2$"))):
        hp, hc = strain(np.moveaxis(W, 0, 1), L, [th], [0.0])
        hp, hc = hp[:, 0, 0], hc[:, 0, 0]
        ex = np.array([exact_strain(tt, rext, [th], [0.0]) for tt in t[::10]])
        a = ax[1 + k]
        a.plot(t, rext * hp, "C0", label="$r\\,h_+$ GH evolution")
        a.plot(t, rext * hc, "C3", label="$r\\,h_\\times$ GH evolution")
        a.plot(t[::10], rext * ex[:, 0, 0, 0], "k.", ms=3, label="exact (linearised)")
        a.plot(t[::10], rext * ex[:, 1, 0, 0], "k.", ms=3)
        err = np.abs(hp[::10] - ex[:, 0, 0, 0]).max() / np.abs(ex[:, 0, 0, 0]).max()
        a.set(xlabel="$t\\;[M]$", ylabel="$r\\,h$", title=f"$r$={rext:.0f}, {lab}: max rel. err {err:.1e}")
        a.legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(MED, "nr_validation.png"), dpi=130)
    cons = pr["cons"]
    print("orders", order, "max RMS|C| / max RMS|h|", cons[:, 1].max() / cons[:, 2].max())


def fig_pattern():
    pr = np.load(os.path.join(OUT, "nr_production.npz"))
    L, t, W, rext = int(pr["L"]), pr["wave_t"], pr["wave"], float(pr["rext"])
    th = np.linspace(0.02, np.pi - 0.02, 61)
    ph = np.linspace(0, 2 * np.pi, 121)
    sel = (t > rext + 20) & (t < rext + 40)
    C = np.moveaxis(W[sel], 0, 1)
    hp, hc = strain(C, L, th, ph)                 # (nt, th, ph)
    dt = t[1] - t[0]
    flux = (np.gradient(hp, dt, axis=0) ** 2 + np.gradient(hc, dt, axis=0) ** 2).mean(0) * rext**2
    ap = np.sqrt(2 * (hp**2).mean(0)) * rext
    ac = np.sqrt(2 * (hc**2).mean(0)) * rext
    fig = plt.figure(figsize=(16, 4.4))
    a1 = fig.add_subplot(1, 3, 1)
    ct = np.cos(th)
    a1.plot(th, ap.mean(1) / ap.mean(1).max(), "C0", lw=2, label="GH: $|r h_+|$ (avg over $\\phi$)")
    a1.plot(th, ac.mean(1) / ap.mean(1).max(), "C3", lw=2, label="GH: $|r h_\\times|$")
    a1.plot(th, (1 + ct**2) / 2, "k--", label="$(1+\\cos^2\\theta)/2$")
    a1.plot(th, np.abs(ct), "k:", label="$|\\cos\\theta|$")
    fl = flux.mean(1) / flux.mean(1).max()
    a1.plot(th, fl, "C2", lw=2, label="GH: $\\langle\\dot h_+^2+\\dot h_\\times^2\\rangle$")
    a1.plot(th, ((1 + ct**2) ** 2 / 4 + ct**2) / 2, "k-.", lw=1, label="quadrupole flux pattern")
    a1.set(xlabel="$\\theta$ (from orbital axis)", ylabel="normalised", title="Radiation pattern")
    a1.legend(fontsize=7.5)
    a1.grid(alpha=0.3)
    k = np.argmin(abs(t[sel] - (rext + 30)))
    for j, (F, nm) in enumerate(((hp[k], "$r\\,h_+$"), (hc[k], "$r\\,h_\\times$"))):
        a = fig.add_subplot(1, 3, 2 + j, projection="mollweide")
        lon, lat = np.meshgrid(ph - np.pi, np.pi / 2 - th)
        v = np.abs(F).max() * rext
        m = a.pcolormesh(lon, lat, np.roll(F * rext, 60, axis=1), cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
        a.set_title(f"{nm} on the sky at $t$={t[sel][k]:.0f}")
        a.set_xticklabels([])
        fig.colorbar(m, ax=a, orientation="horizontal", pad=0.05, shrink=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(MED, "nr_pattern.png"), dpi=130)
    np.savez(os.path.join(OUT, "nr_pattern.npz"), th=th, ph=ph, ap=ap, ac=ac, flux=flux)


def movie3d():
    pr = np.load(os.path.join(OUT, "nr_production.npz"))
    L, r, S, ts = int(pr["L"]), pr["r"], pr["snaps"], pr["snap_t"]
    sel = r < 47
    r = r[sel]
    ph = np.linspace(0, 2 * np.pi, 97)
    thm = np.linspace(0.01, np.pi - 0.01, 49)
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(projection="3d")
    hp_last, _ = strain(S[len(S) * 2 // 3][:, sel], L, [np.pi / 2], ph)
    vmax = 0.7 * np.abs(hp_last[:, 0, :] * r[:, None]).max()

    def frame(n):
        ax.clear()
        C = np.moveaxis(S[n][:, sel], 0, 0)
        hp_eq, _ = strain(C, L, [np.pi / 2], ph)            # (r, 1, ph)
        F = (hp_eq[:, 0, :] * r[:, None]).real
        R, P_ = np.meshgrid(r, ph, indexing="ij")
        cm = plt.cm.RdBu_r((F / vmax + 1) / 2)
        ax.plot_surface(R * np.cos(P_), R * np.sin(P_), 0 * R, facecolors=cm, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
        hp_m, _ = strain(C, L, thm, [0.0, np.pi])           # meridional half-planes phi = 0, pi
        for j, sgn in ((0, 1), (1, -1)):
            G = hp_m[:, :, j] * r[:, None]
            Rm, Tm = np.meshgrid(r, thm, indexing="ij")
            cm = plt.cm.RdBu_r((G / vmax + 1) / 2)
            cm[..., 3] = 0.85
            ax.plot_surface(sgn * Rm * np.sin(Tm), 0 * Rm, Rm * np.cos(Tm), facecolors=cm, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
        ax.set(xlim=(-47, 47), ylim=(-47, 47), zlim=(-47, 47), xlabel="x [M]", ylabel="y [M]", zlabel="z [M]")
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_alpha(0.0)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=25, azim=-60 + 0.6 * n)
        ax.set_title(f"$r\\,h_+$ from the GH evolution (equatorial + meridional planes), t = {ts[n]:.0f} M")
        return []

    save(fig, frame, len(ts), "nr_3d", fps=12, gif_dpi=55)
    frame(len(ts) * 2 // 3)
    fig.savefig(os.path.join(MED, "nr_3d.png"), dpi=120)


# ---------------------------------------------------------------- PIC movies
def movie1d():
    d = np.load(os.path.join(OUT, "gw_plasma_1d.npz"))
    from examples.gw_plasma_1d import XA, XB, W, B0, RAMP
    x, ts, Ey, Ez = d["x"], d["snap_t"], d["snap_Ey"], d["snap_Ez"]
    z = np.clip(x - XA - 0.5, 0, None)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    lines = []
    for a, F, mode, c in ((ax[0], Ey, "X", "C3"), (ax[1], Ez, "O", "C0")):
        a.axvspan(XA, XB, color="C2", alpha=0.08, label="magnetised plasma")
        (l1,) = a.plot(x, F[0], c, lw=1)
        (l2,) = a.plot(x, 0 * x, "k:", lw=1.2, label=f"cold-plasma {mode}-mode envelope")
        (l4,) = a.plot(x, 0 * x, "k:", lw=1.2)
        (l3,) = a.plot(x, 0.5 * x * 0, "k--", lw=0.8, alpha=0.6)
        a.set(ylim=(-0.035, 0.035), ylabel=("$E_y$ (X-mode)" if mode == "X" else "$E_z$ (O-mode)"))
        a.legend(loc="upper left", fontsize=8)
        a.grid(alpha=0.3)
        lines.append((l1, l2, l3, l4, F, mode))
    ax[1].set_xlabel("$x\\;[c/\\omega_p]$")
    title = fig.suptitle("")

    def frame(n):
        t = ts[n]
        front = x < t
        for l1, l2, l3, l4, F, mode in lines:
            l1.set_ydata(F[n])
            env = envelope(z, 1e-3, B0, W, 1.0, B0, mode, tau=t - XA - 0.5 - RAMP / 2)
            ok = (x < t - RAMP) & (x > XA)
            l2.set_data(x[ok], env[ok])
            l4.set_data(x[ok], -env[ok])
            l3.set_ydata(np.where(front, 0.03 * np.sin(W * (t - x)) * np.clip((t - x) / RAMP, 0, 1), np.nan))
        title.set_text(f"GW ($\\omega=3\\omega_p$, dashed: strain $\\times 30$) converting into plasma waves, $t={t:.1f}/\\omega_p$")
        return []

    save(fig, frame, len(ts), "gw_plasma_1d", fps=20)


def movie2d():
    d = np.load(os.path.join(OUT, "gw_plasma_2d.npz"))
    NX, NY, DX, XC, YC, R, B0, W, H0 = d["params"]
    t = d["t"]
    ext = (0, NX * DX, 0, NY * DX)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True, sharey=True)
    v = 0.6 * max(np.abs(d["Ez_v"][-1]).max(), np.abs(d["Ez_p"][-1]).max())
    ims = []
    for i, (key, lab) in enumerate((("p", "magnetised plasma disk"), ("v", "magnetised vacuum disk"))):
        for j, (comp, nm) in enumerate((("Ez", "$E_z$ (O-mode, $E\\parallel B_0$)"), ("Bz", "$\\delta B_z$ (X-mode, $E\\perp B_0$)"))):
            a = ax[j, i]
            im = a.imshow(d[f"{comp}_{key}"][0].T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-v, vmax=v)
            a.add_patch(plt.Circle((XC, YC), R, fill=False, ls="--", color="k", lw=0.8))
            a.set_title(f"{nm}: {lab}", fontsize=9)
            ims.append((im, f"{comp}_{key}"))
    for a in ax[1]:
        a.set_xlabel("$x\\;[c/\\omega_p]$")
    for a in ax[:, 0]:
        a.set_ylabel("$y\\;[c/\\omega_p]$")
    fig.colorbar(ims[0][0], ax=ax, shrink=0.6)
    title = fig.suptitle("")

    def frame(n):
        for im, key in ims:
            im.set_data(d[key][n].T)
        title.set_text(f"plane GW ($\\omega=1.5\\omega_p$, $h_+=h_\\times=10^{{-3}}$) crossing a disk with $B_0=0.5$, $t={t[n]:.1f}/\\omega_p$")
        return []

    save(fig, frame, len(t), "gw_plasma_2d", fps=15, gif_dpi=50)
    frame(len(t) - 1)
    fig.savefig(os.path.join(MED, "gw_plasma_2d.png"), dpi=120)


# ---------------------------------------------------------------- connection
def sky():
    """Converted EM intensity on the sky for the NR radiation pattern, B0 tilted 60 deg from the orbital axis."""
    pat = np.load(os.path.join(OUT, "nr_pattern.npz"))
    th, ph, ap, ac = pat["th"], pat["ph"], pat["ap"], pat["ac"]
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    b = np.array([np.sin(np.pi / 3), 0, np.cos(np.pi / 3)])
    ell, wp, wc = 30.0, 1.0, 0.5
    fig = plt.figure(figsize=(16, 8))
    cases = [(3.0, 0.0, "vacuum ($\\omega_p=0$), $\\omega=3$"), (3.0, wp, "plasma, $\\omega=3\\omega_p$"), (1.5, wp, "plasma, $\\omega=1.5\\omega_p$")]
    lon, lat = np.meshgrid(ph - np.pi, np.pi / 2 - th)
    vac_peak = sum(sky_power(ap, ac, TH, PH, b, ell, 3.0, 0.0, 0.0)).max()
    for j, (w, wpp, lab) in enumerate(cases):
        IX, IO = sky_power(ap, ac, TH, PH, b, ell, w, wpp, wc if wpp else 0.0)
        tot = IX + IO
        pk = tot.max() / vac_peak
        for i, (F, nm) in enumerate(((tot / tot.max(), f"intensity / peak (peak = {pk:.3g} x vacuum)"), (IO / np.maximum(tot, 1e-30), "O-mode fraction"))):
            a = fig.add_subplot(2, 3, 1 + j + 3 * i, projection="mollweide")
            m = a.pcolormesh(lon, lat, np.roll(F, 60, axis=1), cmap="magma" if i == 0 else "coolwarm", shading="auto", vmin=0, vmax=1)
            a.set_title(f"{lab}\n{nm}", fontsize=9)
            a.set_xticklabels([])
            fig.colorbar(m, ax=a, orientation="horizontal", pad=0.05, shrink=0.7)
            bl = np.arctan2(b[1], b[0]); bt = np.arccos(b[2])
            a.plot([bl], [np.pi / 2 - bt], "c*", ms=12)
    fig.suptitle("Converted EM intensity per $B_0^2$ after $\\ell=30\\,c/\\omega_p$ (star: $\\hat B_0$, orbital axis at the pole)")
    fig.tight_layout()
    fig.savefig(os.path.join(MED, "sky_conversion.png"), dpi=120)
    # 3D globe animation: sweep the GW frequency through the chirp (omega/omega_p 1.2 -> 4)
    fig = plt.figure(figsize=(7, 6.5))
    axg = fig.add_subplot(projection="3d")
    ws = np.linspace(1.2, 4.0, 72)
    Imax = max((sum(sky_power(ap, ac, TH, PH, b, ell, w, wp, wc))).max() for w in ws)
    X, Y, Z = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)

    def frame(n):
        axg.clear()
        w = ws[n]
        IX, IO = sky_power(ap, ac, TH, PH, b, ell, w, wp, wc)
        I = (IX + IO) / Imax
        rr = 0.35 + 0.65 * I / max(I.max(), 1e-30)
        axg.plot_surface(rr * X, rr * Y, rr * Z, facecolors=plt.cm.magma(I / max(I.max(), 1e-30)), rstride=1, cstride=1, shade=False, linewidth=0)
        axg.quiver(0, 0, 0, *(1.3 * b), color="c", lw=2)
        axg.quiver(0, 0, 0, 0, 0, 1.3, color="k", lw=1)
        axg.text(*(1.4 * b), "$B_0$", color="c")
        axg.text(0, 0, 1.4, "orbital axis")
        axg.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        axg.set_box_aspect((1, 1, 1))
        axg.set_axis_off()
        axg.view_init(elev=20, azim=30 + 2 * n)
        nO, nX = indices(w, wp, wc)
        axg.set_title(f"converted EM intensity, $\\omega/\\omega_p$={w:.2f}  ($n_O$={nO:.2f}, $n_X$={nX:.2f})\nradius and colour: relative intensity", fontsize=9)
        return []

    save(fig, frame, len(ws), "sky_conversion_3d", fps=12, gif_dpi=55)


def precision():
    """One law for both problems: the stored perturbation is resolved to eps x (background / perturbation)."""
    d = np.load(os.path.join(OUT, "pic_storage.npz"))
    off = np.maximum(d["offsets"], 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.loglog(off, np.maximum(d["fid_abs_float32"], 1e-17), "C3o-", label="PIC: absolute position, float32")
    ax.loglog(off, np.maximum(d["fid_cell_float32"], 1e-17), "C0o-", label="PIC: cell index + offset, float32")
    ax.loglog(off, np.maximum(d["fid_abs_float64"], 1e-17), "C1s--", label="PIC: absolute position, float64")
    ax.loglog(off, np.maximum(d["fid_cell_float64"], 1e-17), "C2s--", label="PIC: cell index + offset, float64")
    hs = np.logspace(-1, -20, 60)
    for dt_, c, ls in ((np.float32, "C3", "-"), (np.float64, "C1", "--")):
        err = np.abs((dt_(1) + hs.astype(dt_)) - dt_(1) - hs) / hs
        ax.loglog(1 / hs, np.maximum(err, 1e-17), c, ls=ls, lw=3, alpha=0.35, label=f"NR: store $g_{{xx}}=1+h$, {dt_.__name__}")
    ax.loglog(1 / hs, np.maximum(np.abs(hs.astype(np.float32) - hs) / hs, 1e-17), "C0", lw=3, alpha=0.35, label="NR: store $h=g-\\eta$, float32")
    ax.set(xlabel="background / resolved scale  ($X_0/\\Delta x$ for PIC, $1/h$ for NR)", ylabel="relative error of the stored perturbation", ylim=(1e-17, 1e3))
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)
    ax.set_title("Index + remainder storage removes the background from the roundoff")
    fig.tight_layout()
    fig.savefig(os.path.join(MED, "precision_law.png"), dpi=130)


if __name__ == "__main__":
    jobs = dict(nr=fig_nr, pattern=fig_pattern, movie3d=movie3d, movie1d=movie1d, movie2d=movie2d, sky=sky, precision=precision)
    for k in (jobs if sys.argv[1] == "all" else sys.argv[1:]):
        jobs[k]()
        print("done", k, flush=True)
