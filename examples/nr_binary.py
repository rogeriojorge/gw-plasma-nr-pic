"""Evolve the field of a chirping binary with the nonlinear GH solver.

    python examples/nr_binary.py convergence   # dr = 0.4, 0.2, 0.1 against the exact solution
    python examples/nr_binary.py production    # long run, snapshots + waveform at r = 40
"""
import os, sys, time
import numpy as np
from gwpic.quadrupole import Binary
from gwpic.gh import GHSolver

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


def binary(q0=1e-2):
    return Binary(q0=q0, om0=0.3, tau=60.0, ton=8.0, tend=45.0, toff=6.0)


def convergence(T=20.0, q0=1e-5):
    """Deep linear regime (q0 = 1e-5) so that the O(h^2) nonlinear departure from the
    linearised exact solution is below the truncation error being measured."""
    res = {}
    for dr in (0.4, 0.2, 0.1):
        s = GHSolver(binary(q0), lmax=8, r_in=3.0, r_out=30.0, dr=dr, sponge=(22.0, 1.0))
        Ch, CP = s.initial(0.0)
        t, dt = 0.0, dr / 2
        rows = []
        for n in range(int(round(T / dt))):
            Ch, CP = s.step(t, Ch, CP, dt)
            t += dt
            if n % max(1, int(round(1.0 / dt))) == 0:
                ex, _ = s.initial(t)
                i = (s.r > 4) & (s.r < 20)
                _, _, Cc = s.rhs(t, Ch, CP, diag=True)
                rows.append((t, np.sqrt(np.mean(np.abs(Ch[:, i] - ex[:, i]) ** 2)), np.sqrt(np.mean(Cc[:, i] ** 2)), np.abs(ex[:, i]).max()))
        res[dr] = np.array(rows)
        print(dr, rows[-1], flush=True)
    np.savez(os.path.join(OUT, "nr_convergence.npz"), **{f"dr{dr:g}": v for dr, v in res.items()})


def production(T=95.0, dr=0.2, rext=40.0):
    b = binary()
    s = GHSolver(b, lmax=8, r_in=3.0, r_out=60.0, dr=dr, sponge=(48.0, 1.0))
    Ch, CP = s.initial(0.0)
    t, dt = 0.0, dr / 2
    ie = int(np.argmin(abs(s.r - rext)))
    keep = np.arange(3, len(s.r) - 2, 2)
    snaps, snap_t, wave, cons, wt = [], [], [], [], []
    t0 = time.time()
    for n in range(int(round(T / dt))):
        Ch, CP = s.step(t, Ch, CP, dt)
        t += dt
        wave.append(Ch[:, ie].astype(np.complex64))
        wt.append(t)
        if n % 10 == 9:
            snaps.append(Ch[:, keep].astype(np.complex64))
            snap_t.append(t)
            _, _, Cc = s.rhs(t, Ch, CP, diag=True)
            i = (s.r > 4) & (s.r < 45)
            cons.append((t, np.sqrt(np.mean(Cc[:, i] ** 2)), np.sqrt(np.mean(np.abs(Ch[:, i]) ** 2))))
            print(f"t={t:.1f} |C|={cons[-1][1]:.2e} |h|={cons[-1][2]:.2e} wall={time.time()-t0:.0f}s", flush=True)
    np.savez(os.path.join(OUT, "nr_production.npz"), r=s.r[keep], snaps=np.array(snaps), snap_t=np.array(snap_t),
             wave=np.array(wave), wave_t=np.array(wt), rext=s.r[ie], cons=np.array(cons), L=s.S.L, lmax=s.lmax)


if __name__ == "__main__":
    {"convergence": convergence, "production": production}[sys.argv[1]]()
