"""Primitives, Bellman calculations and phase portrait utilities for Appendix D."""

from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import ListedColormap, BoundaryNorm

plt.rcParams["pdf.fonttype"] = 42

# ---------------------------------------------------------------------
# 0. Style
# ---------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "lines.linewidth": 1.1,
        "axes.linewidth": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)


GAMMA = 0.90
SQ3o2 = np.sqrt(3.0) / 2.0

C_LIGHT = ["#DEEBF7", "#FEE0D2", "#E5F5E0"]
C_GOLD = "#D4A017"
C_DARK_GOLD = "#7A5C00"
C_EQSET = "#6B4E00"
C_STABLE = "#D4A017"
C_UNSTABLE = "#111111"
C_PERIODIC = "#D95F02"
C_TIE12 = "#F3E1C5"
C_TIE123 = "#FFF4BF"
TRAJ_COLOR = "#6E6E6E"
IC_EDGE_COLOR = "#4E4E4E"
VECTOR_COLOR = "#111111"

TRAJECTORY_CACHE = {}
INSET_TRAJECTORY_CACHE = {}

# ---------------------------------------------------------------------
# 1. Experimental primitives
# ---------------------------------------------------------------------
# All analytically specified primitives and equilibria below are entered as
# quotients of integers. NumPy evaluates them in floating point for plotting,
# but no decimal primitive is rationalized after the fact.
SCENARIOS = {
    "corner": {
        "panel": "(a)",
        "title": "Corner equilibrium",
        "eq_type": "corner",
        "B": np.array(
            [
                [37 / 250, 1 / 250, 17 / 125],
                [7 / 500, 43 / 250, 3 / 100],
                [1 / 20, 21 / 500, 21 / 250],
            ]
        ),
        "r": np.array([1, 22 / 17, 27 / 17]),
        "d_star": np.array([17 / 50, 33 / 100, 33 / 100]),
        "T": 30.0,
    },
    "sliding": {
        "panel": "(b)",
        "title": "Sliding equilibrium",
        "eq_type": "sliding",
        "B": np.array(
            [
                [7 / 100, 1 / 10, 1 / 10],
                [1 / 50, 19 / 200, 1 / 8],
                [29 / 200, 1 / 50, 1 / 40],
            ]
        ),
        "r": np.array([1, 1, 13 / 18]),
        "d_star": np.array([2 / 5, 7 / 20, 1 / 4]),
        "T": 30.0,
    },
    "inner": {
        "panel": "(c)",
        "title": "Interior cell equilibrium",
        "eq_type": "inner",
        "B": np.array(
            [
                [1 / 20, 13 / 100, 3 / 100],
                [11 / 100, 3 / 25, 1 / 25],
                [7 / 50, 7 / 100, 3 / 50],
            ]
        ),
        "r": np.array([1, 1, 28]),
        "d_star": np.array([3 / 10, 8 / 25, 19 / 50]),
        "T": 30.0,
    },
    "continuum": {
        "panel": "(d)",
        "title": "Continuum of equilibria",
        "eq_type": "continuum",
        # Demand matrix for the top row of Figure 5.
        "B": np.array(
            [
                [9 / 50, 7 / 100, 1 / 4],
                [9 / 100, 4 / 25, 1 / 4],
                [1 / 20, 3 / 20, 1 / 10],
            ]
        ),
        "r": np.ones(3),
        "d_star": np.array([52 / 205, 71 / 205, 2 / 5]),
        "T": 30.0,
        # Exact endpoints of the MFE segment for these primitives.
        "eq_segment": (
            np.array([79 / 410, 167 / 410, 2 / 5]),
            np.array([129 / 410, 117 / 410, 2 / 5]),
        ),
    },
    "multiplicity": {
        "panel": "(e)",
        "title": "Robust equilibrium multiplicity",
        "eq_type": "multiplicity",
        # Full-demand example with multiple equilibria.
        "B": np.array(
            [
                [43111 / 100000, 13 / 1000, 89 / 100000],
                [191 / 20000, 2 / 25, 9 / 20000],
                [1 / 250, 7 / 500, 1 / 500],
            ]
        ),
        "r": np.array([18619 / 89000, 1 / 450, 641 / 2000]),
        "T": 45.0,
        "equilibria": [
            {
                "name": "stable sliding",
                "kind": "stable_sliding",
                "d": np.array(
                    [
                        605851969 / 697507000,
                        107 / 1000,
                        8510891 / 348753500,
                    ]
                ),
                "hubs": (0, 2),
                "lambda": 734605431 / 15519530750,
                "sliding_eigenvalue": -1.0,
            },
            {
                "name": "unstable sliding",
                "kind": "unstable_sliding",
                "d": np.array([89 / 100, 1 / 10, 1 / 100]),
                "hubs": (0, 2),
                "lambda": 383 / 22750,
                "sliding_eigenvalue": 2303 / 260,
            },
            {
                "name": "cell",
                "kind": "cell",
                "d": np.array(
                    [
                        407011 / 450000,
                        42319 / 450000,
                        67 / 45000,
                    ]
                ),
                "hub": 0,
            },
        ],
    },
    "periodic": {
        "panel": "(f)",
        "title": "Open-tie periodic orbit",
        "eq_type": "periodic",
        # Full-demand counterexample.  Here b=(1,1,1/5), Q is the matrix
        # displayed in the paper, and B_ij=b_i q_ij.
        "B": np.array(
            [
                [9 / 20, 9 / 20, 1 / 10],
                [1 / 10, 1 / 10, 4 / 5],
                [2 / 25, 2 / 25, 1 / 25],
            ]
        ),
        "r": np.array([21 / 20, 7 / 5, 1 / 10]),
        "gamma": 1 / 2,
        "d_star": np.array([3 / 10, 7 / 20, 7 / 20]),
        # alpha=0.014 keeps the exact control strictly in [0,1].
        "orbit_amplitude": 7 / 500,
        "eq_segment": (
            np.array([12 / 55, 22 / 55, 21 / 55]),
            np.array([2 / 5, 13 / 45, 14 / 45]),
        ),
        "T": 2 * np.pi,
    },
}


# ---------------------------------------------------------------------
# 2. Model and numerical helpers
# ---------------------------------------------------------------------
def precompute(B):
    b = B.sum(axis=1)
    Q = B / b[:, None]
    return b, Q


def branch_scores_fast(d, B, Q, b, r, gamma=GAMMA):
    """Fast branch scores V_k^(k) for all pure hubs using one linear solve."""
    d = np.asarray(d, dtype=float)
    d = np.clip(d, 1e-14, None)
    d = d / d.sum()
    m = np.minimum(1.0, b / d)
    g = m * r
    base = np.eye(len(d)) - gamma * (m[:, None] * Q)
    v = -gamma * (1.0 - m)
    zp = np.linalg.solve(base, np.column_stack([g, v]))
    z, p = zp[:, 0], zp[:, 1]
    return z / (1.0 + p)


def pure_hub_flow(d, B, Q, b, k):
    """Affine population flow generated by pure hub k at state d."""
    d = np.asarray(d, dtype=float)
    d = np.clip(d, 1e-14, None)
    d = d / d.sum()

    I = d > b
    inflow = np.where(I[:, None], B, d[:, None] * Q).sum(axis=0)
    surplus = np.maximum(d - b, 0.0).sum()
    inflow[k] += surplus
    return inflow - d


def best_hub(d, B, Q, b, r, gamma=GAMMA):
    scores = branch_scores_fast(d, B, Q, b, r, gamma)
    return int(np.argmax(scores))


def active_hubs(d, B, Q, b, r, gamma=GAMMA, tol=1e-5):
    scores = branch_scores_fast(d, B, Q, b, r, gamma)
    mx = scores.max()
    return np.flatnonzero(scores >= mx - tol), scores


def min_norm_convex_combination(flows):
    """Minimum-norm point in the convex hull of a small list of tangent vectors."""
    flows = np.asarray(flows, dtype=float)
    m = len(flows)
    best_w = np.zeros(m)
    best_v = None
    best_norm = np.inf

    # Enumerate vertices, edges, and the full triangle. This avoids a QP dependency.
    indices = list(range(m))
    subsets = []
    for size in range(1, m + 1):
        subsets.extend(combinations(indices, size))

    for sub in subsets:
        sub = list(sub)
        V = flows[sub]
        s = len(sub)
        if s == 1:
            w_sub = np.ones(1)
        elif s == 2:
            f0, f1 = V[0], V[1]
            diff = f0 - f1
            den = float(np.dot(diff, diff))
            lam = 0.0 if den < 1e-14 else -float(np.dot(f1, diff)) / den
            lam = float(np.clip(lam, 0.0, 1.0))
            w_sub = np.array([lam, 1.0 - lam])
        else:
            G = V @ V.T
            KKT = np.block([[2.0 * G, np.ones((s, 1))], [np.ones((1, s)), np.zeros((1, 1))]])
            rhs = np.r_[np.zeros(s), 1.0]
            try:
                sol = np.linalg.solve(KKT, rhs)
                w_sub = sol[:s]
            except np.linalg.LinAlgError:
                continue
            if np.any(w_sub < -1e-10):
                continue
            w_sub = np.maximum(w_sub, 0.0)
            w_sub = w_sub / w_sub.sum()

        v = w_sub @ V
        nv = float(np.dot(v, v))
        if nv < best_norm:
            best_norm = nv
            best_v = v
            best_w = np.zeros(m)
            for idx, ww in zip(sub, w_sub):
                best_w[idx] = ww

    return best_v, best_w


def relaxed_filippov_flow(d, B, Q, b, r, gamma=GAMMA, active_tol=2e-4):
    """A numerical selection of the Filippov set used only for trajectory drawing."""
    d = np.asarray(d, dtype=float)
    d = np.maximum(d, 1e-14)
    d = d / d.sum()

    hubs, _ = active_hubs(d, B, Q, b, r, gamma, tol=active_tol)
    flows = np.array([pure_hub_flow(d, B, Q, b, k) for k in hubs])

    if len(hubs) == 1:
        return flows[0]

    v, _ = min_norm_convex_combination(flows)
    return v


def project_simplex(d):
    d = np.maximum(np.asarray(d, dtype=float), 0.0)
    s = d.sum()
    if s <= 0:
        return np.ones_like(d) / len(d)
    return d / s


def euler_run(B, Q, b, r, d0, T, dt=0.01, gamma=GAMMA):
    """Explicit-Euler integration of the plotting selection.

    The purpose is visual: the plotted tie-broken dynamics are represented by a
    Filippov inclusion, so this routine draws a representative relaxed
    selection rather than claiming to be an event-resolving solver.
    """
    d = project_simplex(d0)
    t = 0.0
    ts = [0.0]
    ds = [d.copy()]

    while t < T - 1e-12:
        h = min(dt, T - t)
        v = relaxed_filippov_flow(d, B, Q, b, r, gamma)
        d = project_simplex(d + h * v)
        t += h
        ts.append(t)
        ds.append(d.copy())

    return np.array(ts), np.array(ds)


def periodic_counterexample_orbit(case, n=1200, alpha=None):
    """Exact periodic Best-Response solution and its admissible mixing weights."""
    if alpha is None:
        alpha = float(case["orbit_amplitude"])
    tt = np.linspace(0.0, 2.0 * np.pi, n)
    z = 7.0 / 20.0 + alpha * np.cos(tt)
    x = 3.0 / 10.0 + (10.0 / 7.0) * alpha * np.sin(tt) - (18.0 / 7.0) * alpha * np.cos(tt)
    xdot = (10.0 / 7.0) * alpha * np.cos(tt) + (18.0 / 7.0) * alpha * np.sin(tt)
    u = (xdot - 9.0 / 50.0 + (13.0 / 20.0) * x + (1.0 / 10.0) * z) / (z - 1.0 / 5.0)
    ds = np.column_stack([x, 1.0 - x - z, z])
    return tt, ds, u


def periodic_selection_flow(d, case, B, Q, b, r):
    """State-dependent admissible selection extending the exact cycle control.

    On the open tie region, hubs 1 and 2 are both optimal.  The formula below
    agrees with the exact time-dependent control on the displayed orbit.  Away
    from that tie region we revert to a pure maximizing hub.
    """
    d = project_simplex(d)
    gamma = case.get("gamma", GAMMA)
    hubs, _ = active_hubs(d, B, Q, b, r, gamma=gamma, tol=1e-7)
    if 0 in hubs and 1 in hubs and d[2] > b[2] + 1e-10:
        alpha = float(case["orbit_amplitude"])
        x, z = float(d[0]), float(d[2])
        cos_t = (z - 7.0 / 20.0) / alpha
        sin_t = (7.0 * (x - 3.0 / 10.0) + 18.0 * (z - 7.0 / 20.0)) / (10.0 * alpha)
        xdot_target = (10.0 / 7.0) * alpha * cos_t + (18.0 / 7.0) * alpha * sin_t
        denom = z - 1.0 / 5.0
        u = (xdot_target - 9.0 / 50.0 + (13.0 / 20.0) * x + (1.0 / 10.0) * z) / denom
        u = float(np.clip(u, 0.0, 1.0))
        return u * pure_hub_flow(d, B, Q, b, 0) + (1.0 - u) * pure_hub_flow(d, B, Q, b, 1)

    k = best_hub(d, B, Q, b, r, gamma=gamma)
    return pure_hub_flow(d, B, Q, b, k)


# ---------------------------------------------------------------------
# 3. Ternary plotting helpers
# ---------------------------------------------------------------------
def tc(d):
    return d[1] + 0.5 * d[2], d[2] * SQ3o2


def tca(D):
    return D[:, 1] + 0.5 * D[:, 2], D[:, 2] * SQ3o2


def draw_simplex(ax, labels=(r"$d_1=1$", r"$d_2=1$", r"$d_3=1$")):
    tri = np.array([[0, 0], [1, 0], [0.5, SQ3o2], [0, 0]])
    ax.plot(tri[:, 0], tri[:, 1], "k-", lw=1.0, zorder=10)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.13, SQ3o2 + 0.12)
    ax.set_aspect("equal")
    ax.axis("off")
    # Keep the vertex labels close to their own simplex.  This prevents the
    # right label of one panel from colliding with the left label of the next.
    ax.text(-0.018, -0.030, labels[0], ha="right", va="top", fontsize=8)
    ax.text(1.018, -0.030, labels[1], ha="left", va="top", fontsize=8)
    ax.text(0.5, SQ3o2 + 0.040, labels[2], ha="center", va="bottom", fontsize=8)


def draw_supply_boundaries(ax, b, **kw):
    style = {"color": "#333", "lw": 0.75, "ls": "--", "alpha": 0.62, "zorder": 8}
    style.update(kw)
    for i in range(3):
        if b[i] <= 0 or b[i] >= 1:
            continue
        others = [x for x in range(3) if x != i]
        pts = []
        for dj in (0.0, 1.0 - b[i]):
            dk = 1.0 - b[i] - dj
            if dj >= -1e-10 and dk >= -1e-10:
                d = np.zeros(3)
                d[i] = b[i]
                d[others[0]] = dj
                d[others[1]] = dk
                pts.append(tc(d))
        if len(pts) == 2:
            ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], **style)


def simplex_grid(n=44, boundary=False):
    lo = 0 if boundary else 1
    pts = []
    for i in range(lo, n + 1):
        for j in range(lo, n + 1 - i):
            k = n - i - j
            if not boundary and k <= 0:
                continue
            pts.append([i / n, j / n, k / n])
    return np.array(pts)


def categorical_region_fill(ax, case, B, Q, b, r, n=90, xlim=None, ylim=None, zorder=0):
    """Fill pure-hub and open-tie regions as solid colored cells."""
    gamma = case.get("gamma", GAMMA)
    sg = simplex_grid(n, boundary=True)
    xg, yg = tca(sg)
    if xlim is not None and ylim is not None:
        keep = (xg >= xlim[0]) & (xg <= xlim[1]) & (yg >= ylim[0]) & (yg <= ylim[1])
        sg, xg, yg = sg[keep], xg[keep], yg[keep]

    if case["eq_type"] in ("continuum", "periodic"):
        vals = [optimal_region_code(d, B, Q, b, r, gamma=gamma, tol=1e-9) for d in sg]
        cmap = ListedColormap([C_LIGHT[0], C_LIGHT[1], C_LIGHT[2], C_TIE12, C_TIE123])
        norm = BoundaryNorm(np.arange(-0.5, 5.5, 1.0), cmap.N)
    else:
        vals = [best_hub(d, B, Q, b, r, gamma=gamma) for d in sg]
        cmap = ListedColormap(C_LIGHT)
        norm = BoundaryNorm(np.arange(-0.5, 3.5, 1.0), cmap.N)

    triang = mtri.Triangulation(xg, yg)
    ax.tripcolor(
        triang, np.asarray(vals), shading="flat", cmap=cmap, norm=norm, alpha=1.0, zorder=zorder
    )


def optimal_region_code(d, B, Q, b, r, gamma=GAMMA, tol=1e-10):
    hubs, _ = active_hubs(d, B, Q, b, r, gamma=gamma, tol=tol)
    rt = tuple(int(h + 1) for h in hubs)
    if rt == (1,):
        return 0
    if rt == (2,):
        return 1
    if rt == (3,):
        return 2
    if rt == (1, 2):
        return 3
    return 4


def make_initial_conditions():
    e = 0.05
    raw = [
        [1 - 2 * e, e, e],
        [e, 1 - 2 * e, e],
        [e, e, 1 - 2 * e],
        [0.5 - e, 0.5 - e, 2 * e],
        [0.5 - e, 2 * e, 0.5 - e],
        [2 * e, 0.5 - e, 0.5 - e],
        [0.60, 0.20, 0.20],
        [0.20, 0.60, 0.20],
        [0.20, 0.20, 0.60],
        [0.45, 0.45, 0.10],
        [0.45, 0.10, 0.45],
        [0.10, 0.45, 0.45],
    ]
    return [project_simplex(r) for r in raw]


def add_trajectory_arrows(ax, x, y, color, n_arrows=2):
    if len(x) < 10:
        return
    start = max(2, int(0.16 * len(x)))
    stop = max(start + 1, int(0.84 * len(x)))
    idxs = np.linspace(start, stop, n_arrows, dtype=int)
    for idx in idxs:
        if idx + 1 >= len(x):
            continue
        dx, dy = x[idx + 1] - x[idx], y[idx + 1] - y[idx]
        if np.hypot(dx, dy) < 1e-10:
            continue
        ax.annotate(
            "",
            xy=(x[idx + 1], y[idx + 1]),
            xytext=(x[idx], y[idx]),
            arrowprops=dict(arrowstyle="->", color=color, lw=0.58, mutation_scale=5.7, alpha=0.72),
            zorder=5,
        )


# ---------------------------------------------------------------------
# 4. Plot construction
# ---------------------------------------------------------------------
def cached_case_trajectories(case, B, Q, b, r, gamma):
    key = id(case)
    if key not in TRAJECTORY_CACHE:
        curves = []
        for d0 in make_initial_conditions():
            _, ds = euler_run(B, Q, b, r, d0, T=case.get("T", 30.0), dt=0.02, gamma=gamma)
            curves.append((d0, ds))
        TRAJECTORY_CACHE[key] = curves
    return TRAJECTORY_CACHE[key]


def cached_multiplicity_inset_trajectories(case, B, Q, b, r, gamma):
    key = id(case)
    if key not in INSET_TRAJECTORY_CACHE:
        d_st = case["equilibria"][0]["d"]
        d_un = case["equilibria"][1]["d"]
        d_cell = case["equilibria"][2]["d"]
        local_starts = [
            0.92 * d_un + 0.08 * d_st,
            0.75 * d_un + 0.25 * d_st,
            0.92 * d_un + 0.08 * d_cell,
            0.75 * d_un + 0.25 * d_cell,
        ]
        curves = []
        for d0 in local_starts:
            _, ds = euler_run(B, Q, b, r, d0, T=55.0, dt=0.005, gamma=gamma)
            curves.append((d0, ds))
        INSET_TRAJECTORY_CACHE[key] = curves
    return INSET_TRAJECTORY_CACHE[key]


def plot_case(ax, case, fill_regions, panel_override=None):
    B = case["B"]
    r = case["r"]
    gamma = case.get("gamma", GAMMA)
    b, Q = precompute(B)

    draw_simplex(ax)

    # Hub-optimal regions as solid filled cells, including open tie regions.
    fill_regions(ax, case, B, Q, b, r, n=96, zorder=1)
    draw_supply_boundaries(ax, b)

    # Direction field.
    ag = simplex_grid(20, boundary=False)
    xa, ya = tca(ag)
    if case["eq_type"] in ("continuum", "periodic"):
        region_codes = np.array(
            [optimal_region_code(d, B, Q, b, r, gamma=gamma, tol=1e-8) for d in ag], dtype=int
        )
    else:
        region_codes = np.array([best_hub(d, B, Q, b, r, gamma=gamma) for d in ag], dtype=int)

    if case["eq_type"] == "periodic":
        flows_a = np.array([periodic_selection_flow(d, case, B, Q, b, r) for d in ag])
    else:
        hubs_a = np.array([best_hub(d, B, Q, b, r, gamma=gamma) for d in ag], dtype=int)
        flows_a = np.array([pure_hub_flow(d, B, Q, b, k) for d, k in zip(ag, hubs_a)])

    vx = flows_a[:, 1] + 0.5 * flows_a[:, 2]
    vy = flows_a[:, 2] * SQ3o2
    sp = np.hypot(vx, vy)
    vx_n = vx / (sp + 1e-12)
    vy_n = vy / (sp + 1e-12)
    for k in np.unique(region_codes):
        mask = region_codes == k
        ax.quiver(
            xa[mask],
            ya[mask],
            vx_n[mask],
            vy_n[mask],
            angles="xy",
            scale_units="xy",
            scale=33,
            width=0.0020,
            headwidth=3.0,
            headlength=4.0,
            headaxislength=3.5,
            color=VECTOR_COLOR,
            alpha=0.68,
            zorder=3,
        )

    # Trajectories.  The periodic panel uses the exact analytic solution;
    # the other panels retain the representative relaxed Filippov selection.
    if case["eq_type"] == "periodic":
        _, ds, u = periodic_counterexample_orbit(case)
        xt, yt = tca(ds)
        ax.plot(xt, yt, color=C_PERIODIC, lw=1.55, alpha=0.96, zorder=7)
        add_trajectory_arrows(ax, xt, yt, C_PERIODIC, n_arrows=5)
        x0, y0 = tc(ds[0])
        ax.plot(x0, y0, "o", color=C_PERIODIC, ms=3.2, mfc="white", mew=0.85, zorder=8)
    else:
        for d0, ds in cached_case_trajectories(case, B, Q, b, r, gamma):
            xt, yt = tca(ds)
            ax.plot(xt, yt, color=TRAJ_COLOR, lw=0.65, alpha=0.82, zorder=4)
            add_trajectory_arrows(ax, xt, yt, TRAJ_COLOR, n_arrows=2)
            x0, y0 = tc(d0)
            ax.plot(x0, y0, "o", color=IC_EDGE_COLOR, ms=2.6, mfc="none", mew=0.75, zorder=6)

    # Equilibrium annotation.
    if case["eq_type"] in ("continuum", "periodic"):
        e0, e1 = case["eq_segment"]
        xs = [tc(e0)[0], tc(e1)[0]]
        ys = [tc(e0)[1], tc(e1)[1]]
        ax.plot(xs, ys, color=C_EQSET, lw=2.2, solid_capstyle="round", zorder=9)
    elif case["eq_type"] == "multiplicity":
        for eq in case["equilibria"]:
            xeq, yeq = tc(eq["d"])
            if eq["kind"] == "unstable_sliding":
                ax.plot(
                    xeq,
                    yeq,
                    marker="X",
                    ms=3,
                    color=C_UNSTABLE,
                    mec="white",
                    mew=0.45,
                    ls="none",
                    zorder=11,
                )
            elif eq["kind"] == "stable_sliding":
                ax.plot(
                    xeq,
                    yeq,
                    marker="D",
                    ms=2,
                    color=C_STABLE,
                    mec=C_DARK_GOLD,
                    mew=0.55,
                    ls="none",
                    zorder=11,
                )
            else:
                ax.plot(
                    xeq,
                    yeq,
                    marker="s",
                    ms=2,
                    color=C_STABLE,
                    mec=C_DARK_GOLD,
                    mew=0.55,
                    ls="none",
                    zorder=11,
                )
    else:
        xs, ys = tc(case["d_star"])
        ax.plot(xs, ys, "*", ms=6.3, color=C_GOLD, mec=C_DARK_GOLD, mew=0.58, zorder=10)

    panel = case["panel"] if panel_override is None else panel_override
    ax.set_title(f"{panel} {case['title']}", fontsize=9, pad=1.0)


def tie_broken_selected_hub(d, B, Q, b, r, gamma):
    hubs, _ = active_hubs(d, B, Q, b, r, gamma=gamma, tol=1e-8)
    return int(hubs[0])  # lexicographic tie-breaking


def tiebroken_flow(d, B, Q, b, r, gamma):
    k = tie_broken_selected_hub(d, B, Q, b, r, gamma)
    return pure_hub_flow(d, B, Q, b, k)


def euler_run_tiebroken(B, Q, b, r, d0, T=26.0, dt=0.02, gamma=GAMMA):
    d = project_simplex(d0)
    ts, ds = [0.0], [d.copy()]
    t = 0.0
    while t < T - 1e-12:
        h = min(dt, T - t)
        v = tiebroken_flow(d, B, Q, b, r, gamma)
        d = project_simplex(d + h * v)
        t += h
        ts.append(t)
        ds.append(d.copy())
    return np.array(ts), np.array(ds)
