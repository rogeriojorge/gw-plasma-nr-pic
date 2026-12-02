"""2D3V relativistic electromagnetic particle-in-cell code (Yee FDTD, Boris push,
charge-conserving zig-zag current deposition, linear shape functions).

Units: c = 1, lengths in c/omega_p, time in 1/omega_p, electron charge -1 and
mass 1, reference density 1, immobile neutralising ions.

Particle positions are stored in one of two ways:
    "abs"  : absolute coordinate X (dtype), cell = floor((X - X0)/dx)
    "cell" : integer cell index i (int64) + offset f in [0, 1) (dtype)
Everything else (fields, momenta, arithmetic) uses the same dtype, so the two
runs differ only in how a position is held in memory.

Optional gravitational-wave coupling (transverse-traceless gauge, linear in h,
plane wave along +x with h_yy = -h_zz = -h_plus, h_yz = h_cross): the metric
acts on Maxwell's equations as the effective current
    J_gw = -curl(h.B) - d_t(h.E),
and on particles through dp_x/dt += (d_x h_jk) p_j p_k / (2 gamma),
v_i = (p_i - h_ij p_j)/gamma.
"""
import numpy as np


class Grid:
    def __init__(self, nx, ny, dx, dy, dtype=np.float64):
        self.nx, self.ny, self.dx, self.dy, self.dt_ = nx, ny, dx, dy, dtype
        z = lambda: np.zeros((nx, ny), dtype)
        self.E = [z(), z(), z()]     # Ex(i+1/2,j) Ey(i,j+1/2) Ez(i,j)
        self.B = [z(), z(), z()]     # Bx(i,j+1/2) By(i+1/2,j) Bz(i+1/2,j+1/2)

    def push_B(self, dt):
        Ex, Ey, Ez = self.E
        dx, dy = self.dx, self.dy
        self.B[0] -= dt * (np.roll(Ez, -1, 1) - Ez) / dy
        self.B[1] += dt * (np.roll(Ez, -1, 0) - Ez) / dx
        self.B[2] -= dt * ((np.roll(Ey, -1, 0) - Ey) / dx - (np.roll(Ex, -1, 1) - Ex) / dy)

    def push_E(self, dt, J):
        Bx, By, Bz = self.B
        dx, dy = self.dx, self.dy
        self.E[0] += dt * ((Bz - np.roll(Bz, 1, 1)) / dy - J[0])
        self.E[1] += dt * (-(Bz - np.roll(Bz, 1, 0)) / dx - J[1])
        self.E[2] += dt * ((By - np.roll(By, 1, 0)) / dx - (Bx - np.roll(Bx, 1, 1)) / dy - J[2])

    def div_E(self):
        return (self.E[0] - np.roll(self.E[0], 1, 0)) / self.dx + (self.E[1] - np.roll(self.E[1], 1, 1)) / self.dy

    def energy(self):
        return 0.5 * sum(float(np.sum(f.astype(np.float64) ** 2)) for f in self.E + self.B) * self.dx * self.dy


class Particles:
    """Positions in either 'abs' or 'cell' storage; momenta p (3, N)."""

    def __init__(self, grid, x, y, p, q, mode="cell", X0=0.0, dtype=np.float64):
        self.g, self.mode, self.dt_ = grid, mode, dtype
        self.q = dtype(q)                       # macro-particle charge (density units * cell area)
        self.p = p.astype(dtype)
        gx, gy = grid.nx * grid.dx, grid.ny * grid.dy
        self.L, self.X0 = (gx, gy), (X0, X0)          # the domain corner sits at (X0, X0)
        if mode == "abs":
            self.X = [dtype(X0) + x.astype(dtype), dtype(X0) + y.astype(dtype)]
        else:
            ux, uy = x / grid.dx, y / grid.dy
            self.i = [np.floor(ux).astype(np.int64) % grid.nx, np.floor(uy).astype(np.int64) % grid.ny]
            self.f = [(ux - np.floor(ux)).astype(dtype), (uy - np.floor(uy)).astype(dtype)]

    def local(self):
        """(i, f) per axis, f in cell units in [0, 1)."""
        if self.mode == "cell":
            return self.i, self.f
        g = self.g
        out_i, out_f = [], []
        for a, (d, n) in enumerate(((g.dx, g.nx), (g.dy, g.ny))):
            u = (self.X[a] - self.dt_(self.X0[a])) / self.dt_(d)
            fl = np.floor(u)
            out_i.append(fl.astype(np.int64) % n)
            out_f.append(np.clip(u - fl, 0, np.nextafter(self.dt_(1), self.dt_(0))))
        return out_i, out_f

    def move(self, vx, vy, dt):
        """Advance positions by v dt in the chosen storage."""
        g = self.g
        if self.mode == "cell":
            for a, (v, d, n) in enumerate(((vx, g.dx, g.nx), (vy, g.dy, g.ny))):
                f = self.f[a] + v * self.dt_(dt / d)
                c = np.floor(f)
                self.f[a] = f - c
                self.i[a] = (self.i[a] + c.astype(np.int64)) % n
            return
        for a, (v, L) in enumerate(((vx, self.L[0]), (vy, self.L[1]))):
            X = self.X[a] + v * self.dt_(dt)
            lo, hi = self.dt_(self.X0[a]), self.dt_(self.X0[a] + L)
            X = np.where(X >= hi, X - self.dt_(L), X)
            self.X[a] = np.where(X < lo, X + self.dt_(L), X)


def _w(f):
    return 1 - f, f


def gather(g, i, f):
    """Linear-weight interpolation of staggered Yee fields to particles."""
    nx, ny = g.nx, g.ny

    def interp(F, sx, sy):
        ux, uy = f[0] - sx, f[1] - sy
        cx, cy = np.floor(ux), np.floor(uy)
        wx, wy = ux - cx, uy - cy
        ix = (i[0] + cx.astype(np.int64)) % nx
        iy = (i[1] + cy.astype(np.int64)) % ny
        ix1, iy1 = (ix + 1) % nx, (iy + 1) % ny
        return ((1 - wx) * (1 - wy) * F[ix, iy] + wx * (1 - wy) * F[ix1, iy] + (1 - wx) * wy * F[ix, iy1] + wx * wy * F[ix1, iy1])

    E = [interp(g.E[0], .5, 0), interp(g.E[1], 0, .5), interp(g.E[2], 0, 0)]
    B = [interp(g.B[0], 0, .5), interp(g.B[1], .5, 0), interp(g.B[2], .5, .5)]
    return E, B


def deposit(g, i0, f0, i1, f1, vz, q, dt):
    """Zig-zag (Umeda 2003) charge-conserving current for linear weights."""
    nx, ny, dx, dy = g.nx, g.ny, g.dx, g.dy
    # unwrapped motion in cell units relative to old cell
    # cell-index change; a push moves less than one cell (CFL), so for n < 3 pick the shortest move
    di = []
    for a, n in ((0, nx), (1, ny)):
        d = i1[a] - i0[a]
        if n >= 3:
            d = np.where(d > n // 2, d - n, np.where(d < -(n // 2), d + n, d))
        else:
            df = f1[a].astype(np.float64) - f0[a].astype(np.float64)
            d = np.round(-df).astype(np.int64)
        di.append(d)
    x1, y1 = f0[0].astype(np.float64), f0[1].astype(np.float64)
    x2, y2 = di[0] + f1[0].astype(np.float64), di[1] + f1[1].astype(np.float64)
    ix2, iy2 = np.floor(x2), np.floor(y2)
    xr = np.minimum(np.minimum(0, ix2) + 1, np.maximum(np.maximum(0, ix2), 0.5 * (x1 + x2)))
    yr = np.minimum(np.minimum(0, iy2) + 1, np.maximum(np.maximum(0, iy2), 0.5 * (y1 + y2)))
    J = [np.zeros(nx * ny) for _ in range(3)]
    qa = float(q) / (dx * dy * dt)
    for (xa, ya, xb, yb, cx, cy) in ((x1, y1, xr, yr, 0 * ix2, 0 * iy2), (xr, yr, x2, y2, ix2, iy2)):
        Fx, Fy = qa * (xb - xa) * dx, qa * (yb - ya) * dy
        Wx, Wy = 0.5 * (xa + xb) - cx, 0.5 * (ya + yb) - cy
        ix = (i0[0] + cx.astype(np.int64)) % nx
        iy = (i0[1] + cy.astype(np.int64)) % ny
        ix1, iy1 = (ix + 1) % nx, (iy + 1) % ny
        J[0] += np.bincount(ix * ny + iy, Fx * (1 - Wy), nx * ny) + np.bincount(ix * ny + iy1, Fx * Wy, nx * ny)
        J[1] += np.bincount(ix * ny + iy, Fy * (1 - Wx), nx * ny) + np.bincount(ix1 * ny + iy, Fy * Wx, nx * ny)
    # Jz at nodes, mid-point position
    xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    cx, cy = np.floor(xm), np.floor(ym)
    wx, wy = xm - cx, ym - cy
    ix = (i0[0] + cx.astype(np.int64)) % nx
    iy = (i0[1] + cy.astype(np.int64)) % ny
    ix1, iy1 = (ix + 1) % nx, (iy + 1) % ny
    qz = float(q) / (dx * dy) * vz.astype(np.float64)
    for a, b, w in ((ix, iy, (1 - wx) * (1 - wy)), (ix1, iy, wx * (1 - wy)), (ix, iy1, (1 - wx) * wy), (ix1, iy1, wx * wy)):
        J[2] += np.bincount(a * ny + b, qz * w, nx * ny)
    return [j.reshape(nx, ny).astype(g.dt_) for j in J]


def charge(g, i, f, q):
    nx, ny = g.nx, g.ny
    wx, wy = f[0].astype(np.float64), f[1].astype(np.float64)
    ix1, iy1 = (i[0] + 1) % nx, (i[1] + 1) % ny
    rho = np.zeros(nx * ny)
    for a, b, w in ((i[0], i[1], (1 - wx) * (1 - wy)), (ix1, i[1], wx * (1 - wy)), (i[0], iy1, (1 - wx) * wy), (ix1, iy1, wx * wy)):
        rho += np.bincount(a * ny + b, w, nx * ny)
    return rho.reshape(nx, ny) * float(q) / (g.dx * g.dy)


class Simulation:
    """Electrons (charge q per macro-particle, mass 1) in a fixed neutralising background.

    gw: optional dict(hp, hc, dhp, dhc) of callables (t, x) -> array, the plus/cross
        strain and their time derivatives for a plane wave travelling along +x.
    Bext: optional callable (x, y) -> (Bx, By, Bz) external magnetic field (not evolved).
    smooth: number of 1-2-1 binomial passes applied to the current (0 = exact charge conservation).
    """

    def __init__(self, grid, parts, dt, gw=None, Bext=None, rho_bg=None, smooth=0):
        self.g, self.P, self.dt, self.t, self.smooth = grid, parts, dt, 0.0, smooth
        self.gw, self.Bext = gw, Bext
        i, f = parts.local()
        self.rho_bg = -charge(grid, i, f, parts.q) if rho_bg is None else rho_bg
        self.hE_prev = None

    def _x_of(self, i, f, shift=0.0):
        return (i + f.astype(np.float64) - shift) * self.g.dx

    def step(self):
        g, P, dt, t = self.g, self.P, self.dt, self.t
        dtp = g.dt_
        i0, f0 = P.local()
        i0, f0 = [a.copy() for a in i0], [a.copy() for a in f0]
        E, B = gather(g, i0, f0)
        xp = self._x_of(i0[0], f0[0])
        if self.Bext is not None:
            Be = self.Bext(xp, (i0[1] + f0[1].astype(np.float64)) * g.dy)
            B = [B[k] + dtp(1) * Be[k].astype(dtp) for k in range(3)]
        # Boris push (q/m = -1)
        qm = dtp(-0.5 * dt)
        um = [P.p[k] + qm * E[k] for k in range(3)]
        gam = np.sqrt(1 + um[0] ** 2 + um[1] ** 2 + um[2] ** 2)
        tv = [qm * B[k] / gam for k in range(3)]
        t2 = 1 + tv[0] ** 2 + tv[1] ** 2 + tv[2] ** 2
        sv = [2 * tv[k] / t2 for k in range(3)]
        cr = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        c1 = cr(um, tv)
        up = [um[k] + c1[k] for k in range(3)]
        c2 = cr(up, sv)
        p = [um[k] + c2[k] + qm * E[k] for k in range(3)]
        if self.gw is not None:  # geodesic term, TT gauge, plane wave along x: d_x h = -dh/dt
            th = t + 0.5 * dt
            ga = np.sqrt(1 + p[0] ** 2 + p[1] ** 2 + p[2] ** 2)
            dhp, dhc = (dtp(-1) * self.gw[k](th, xp).astype(dtp) for k in ("dhp", "dhc"))
            p[0] = p[0] + dtp(dt) * (dhp * (p[2] ** 2 - p[1] ** 2) + 2 * dhc * p[1] * p[2]) / (2 * ga)
        P.p = np.stack(p)
        gam = np.sqrt(1 + P.p[0] ** 2 + P.p[1] ** 2 + P.p[2] ** 2)
        v = [P.p[k] / gam for k in range(3)]
        if self.gw is not None:
            hp, hc = (self.gw[k](t + 0.5 * dt, xp).astype(dtp) for k in ("hp", "hc"))
            v = [v[0], v[1] + (hp * P.p[1] - hc * P.p[2]) / gam, v[2] - (hp * P.p[2] + hc * P.p[1]) / gam]
        P.move(v[0], v[1], dt)
        i1, f1 = P.local()
        J = deposit(g, i0, f0, i1, f1, v[2], P.q, dt)
        for _ in range(self.smooth):  # 1-2-1 binomial filter (Gauss law then holds for the filtered charge)
            for a in (0, 1):
                J = [0.25 * (np.roll(j, 1, a) + 2 * j + np.roll(j, -1, a)) for j in J]
        g.push_B(0.5 * dt)
        if self.gw is not None:
            J = [J[k] + self._gw_current(t + 0.5 * dt)[k] for k in range(3)]
        g.push_E(dt, J)
        g.push_B(0.5 * dt)
        self.t += dt

    def _gw_current(self, t):
        """J_gw = -curl(h.B) - d_t(h.E) on the Yee grid (2D, d_z = 0)."""
        g, gw, dtp = self.g, self.gw, self.g.dt_
        nx, dx = g.nx, g.dx
        xi = np.arange(nx) * dx
        xh = xi + 0.5 * dx
        Bx, By, Bz = [b.astype(np.float64) for b in g.B]
        if self.Bext is not None:
            yi = np.arange(g.ny) * g.dy
            By = By + self.Bext(xh[:, None], yi[None, :])[1]
            Bz = Bz + self.Bext(xh[:, None], yi[None, :] + 0.5 * g.dy)[2]
        hp, hc = gw["hp"](t, xh)[:, None], gw["hc"](t, xh)[:, None]
        # V = h.B ; V_y at By location (i+1/2, j), V_z at Bz location (i+1/2, j+1/2)
        Bz_at_By = 0.5 * (Bz + np.roll(Bz, 1, 1))
        By_at_Bz = 0.5 * (By + np.roll(By, -1, 1))
        Vy = -hp * By + hc * Bz_at_By
        Vz = hc * By_at_Bz + hp * Bz
        Jx = -(Vz - np.roll(Vz, 1, 1)) / g.dy
        Jy = (Vz - np.roll(Vz, 1, 0)) / dx
        Jz = -(Vy - np.roll(Vy, 1, 0)) / dx
        # -d_t(h.E): lagged difference of the product (second order small)
        Ey, Ez = g.E[1].astype(np.float64), g.E[2].astype(np.float64)
        hpi, hci = gw["hp"](t - 0.5 * self.dt, xi)[:, None], gw["hc"](t - 0.5 * self.dt, xi)[:, None]
        hE = (-hpi * Ey + hci * Ez, hci * Ey + hpi * Ez)
        if self.hE_prev is not None:
            Jy = Jy - (hE[0] - self.hE_prev[0]) / self.dt
            Jz = Jz - (hE[1] - self.hE_prev[1]) / self.dt
        self.hE_prev = hE
        return [Jx.astype(dtp), Jy.astype(dtp), Jz.astype(dtp)]

    def diagnostics(self):
        P = self.P
        gam = np.sqrt(1 + np.sum(P.p.astype(np.float64) ** 2, 0))
        kin = float(np.sum(gam - 1)) * abs(float(P.q))  # |q| = n dx dy / ppc is the macro-particle weight
        i, f = P.local()
        gauss = self.g.div_E() - (charge(self.g, i, f, P.q) + self.rho_bg)
        return dict(t=self.t, kin=kin, field=self.g.energy(), gauss=float(np.abs(gauss).max()))


def thermal_plasma(nx, ny, dx, ppc, vth, mode, dtype, X0=0.0, drift=None, seed=0):
    """Uniform electron plasma (density 1) with Maxwellian momenta (+ optional drift function)."""
    rng = np.random.default_rng(seed)
    g = Grid(nx, ny, dx, dx, dtype)
    N = nx * ny * ppc
    x = rng.uniform(0, nx * dx, N)
    y = rng.uniform(0, ny * dx, N)
    p = rng.normal(0, vth, (3, N))
    if drift is not None:
        p = p + drift(x, y, rng)
    q = -dx * dx / ppc
    return g, Particles(g, x, y, p, q, mode, X0, dtype)
