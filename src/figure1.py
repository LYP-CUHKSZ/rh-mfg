"""Figure 1. Periodic mixing and selection under a common order."""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.tri as mtri
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm

import phase_common as base


case_br = dict(base.SCENARIOS["periodic"])
case_tb = {
    "panel": "(b)",
    "title": "Tie-broken dynamics",
    "eq_type": "tiebroken",
    "B": case_br["B"],
    "r": case_br["r"],
    "gamma": case_br["gamma"],
    "d_star": case_br["eq_segment"][1],
    "T": 26.0,
}


def categorical_region_fill_tiebroken(ax, B, Q, b, r, gamma, n=90, xlim=None, ylim=None, zorder=0):
    sg = base.simplex_grid(n, boundary=True)
    xg, yg = base.tca(sg)
    if xlim is not None and ylim is not None:
        keep = (xg >= xlim[0]) & (xg <= xlim[1]) & (yg >= ylim[0]) & (yg <= ylim[1])
        sg, xg, yg = sg[keep], xg[keep], yg[keep]
    vals = [base.tie_broken_selected_hub(d, B, Q, b, r, gamma) for d in sg]
    cmap = ListedColormap(base.C_LIGHT)
    norm = BoundaryNorm(np.arange(-0.5, 3.5, 1.0), cmap.N)
    triang = mtri.Triangulation(xg, yg)
    ax.tripcolor(
        triang, np.asarray(vals), shading="flat", cmap=cmap, norm=norm, alpha=1.0, zorder=zorder
    )


def add_periodic_inset(ax, case):
    B = case["B"]
    r = case["r"]
    b, Q = base.precompute(B)
    iax = ax.inset_axes([0.055, 0.645, 0.44, 0.245])
    xlim = (0.432, 0.604)
    ylim = (0.263, 0.338)
    base.categorical_region_fill(iax, case, B, Q, b, r, n=220, xlim=xlim, ylim=ylim, zorder=1)

    # Sparser and larger local vector field.
    ag = base.simplex_grid(80, boundary=False)
    xa, ya = base.tca(ag)
    keep = (xa >= xlim[0]) & (xa <= xlim[1]) & (ya >= ylim[0]) & (ya <= ylim[1])
    ag, xa, ya = ag[keep], xa[keep], ya[keep]
    flows = np.array([base.periodic_selection_flow(d, case, B, Q, b, r) for d in ag])
    vx = flows[:, 1] + 0.5 * flows[:, 2]
    vy = flows[:, 2] * base.SQ3o2
    sp = np.hypot(vx, vy)
    vx, vy = vx / (sp + 1e-12), vy / (sp + 1e-12)
    iax.quiver(
        xa,
        ya,
        vx,
        vy,
        angles="xy",
        scale_units="xy",
        scale=170,
        width=0.0088,
        headwidth=4.15,
        headlength=5.9,
        headaxislength=5.1,
        color=base.VECTOR_COLOR,
        alpha=0.80,
        zorder=3,
    )

    # MFE segment.
    e0, e1 = case["eq_segment"]
    xe = [base.tc(e0)[0], base.tc(e1)[0]]
    ye = [base.tc(e0)[1], base.tc(e1)[1]]
    iax.plot(xe, ye, color=base.C_EQSET, lw=2.2, solid_capstyle="round", zorder=6)

    # Three separated cycles, spaced to cover the MFE segment region.
    outer = float(case["orbit_amplitude"])
    amps = [0.0047, 0.0094, outer]
    widths = [0.95, 1.15, 1.40]
    vis = [0.74, 0.84, 0.96]
    for a, lw, av in zip(amps, widths, vis):
        _, ds, _ = base.periodic_counterexample_orbit(case, alpha=a, n=1600)
        xt, yt = base.tca(ds)
        iax.plot(xt, yt, color=base.C_PERIODIC, lw=lw, alpha=av, zorder=7)
        base.add_trajectory_arrows(iax, xt, yt, base.C_PERIODIC, n_arrows=3)

    iax.set_xlim(*xlim)
    iax.set_ylim(*ylim)
    iax.set_xticks([])
    iax.set_yticks([])
    for spine in iax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#555555")


def plot_best_response(ax, case):
    B = case["B"]
    r = case["r"]
    gamma = case.get("gamma", base.GAMMA)
    b, Q = base.precompute(B)
    base.draw_simplex(ax)
    base.categorical_region_fill(ax, case, B, Q, b, r, n=96, zorder=1)
    base.draw_supply_boundaries(ax, b)
    ag = base.simplex_grid(20, boundary=False)
    region_codes = np.array(
        [base.optimal_region_code(d, B, Q, b, r, gamma=gamma, tol=1e-8) for d in ag], dtype=int
    )
    xa, ya = base.tca(ag)
    flows = np.array([base.periodic_selection_flow(d, case, B, Q, b, r) for d in ag])
    vx = flows[:, 1] + 0.5 * flows[:, 2]
    vy = flows[:, 2] * base.SQ3o2
    sp = np.hypot(vx, vy)
    vx, vy = vx / (sp + 1e-12), vy / (sp + 1e-12)
    for k in np.unique(region_codes):
        mask = region_codes == k
        ax.quiver(
            xa[mask],
            ya[mask],
            vx[mask],
            vy[mask],
            angles="xy",
            scale_units="xy",
            scale=33,
            width=0.0020,
            headwidth=3.0,
            headlength=4.0,
            headaxislength=3.5,
            color=base.VECTOR_COLOR,
            alpha=0.68,
            zorder=3,
        )
    _, ds, _ = base.periodic_counterexample_orbit(
        case, alpha=float(case["orbit_amplitude"]), n=1600
    )
    xt, yt = base.tca(ds)
    ax.plot(xt, yt, color=base.C_PERIODIC, lw=1.7, alpha=0.96, zorder=7)
    base.add_trajectory_arrows(ax, xt, yt, base.C_PERIODIC, n_arrows=5)
    # no initial point on the cycle
    e0, e1 = case["eq_segment"]
    xs = [base.tc(e0)[0], base.tc(e1)[0]]
    ys = [base.tc(e0)[1], base.tc(e1)[1]]
    ax.plot(xs, ys, color=base.C_EQSET, lw=2.2, solid_capstyle="round", zorder=9)
    ax.set_title("(a) Best-Response dynamics", fontsize=9, pad=1.0)


def plot_tiebroken(ax, case):
    B = case["B"]
    r = case["r"]
    gamma = case.get("gamma", base.GAMMA)
    b, Q = base.precompute(B)
    base.draw_simplex(ax)
    categorical_region_fill_tiebroken(ax, B, Q, b, r, gamma, n=96, zorder=1)
    base.draw_supply_boundaries(ax, b)
    ag = base.simplex_grid(20, boundary=False)
    xa, ya = base.tca(ag)
    hubs = np.array([base.tie_broken_selected_hub(d, B, Q, b, r, gamma) for d in ag], dtype=int)
    flows = np.array([base.pure_hub_flow(d, B, Q, b, k) for d, k in zip(ag, hubs)])
    vx = flows[:, 1] + 0.5 * flows[:, 2]
    vy = flows[:, 2] * base.SQ3o2
    sp = np.hypot(vx, vy)
    vx, vy = vx / (sp + 1e-12), vy / (sp + 1e-12)
    for k in np.unique(hubs):
        mask = hubs == k
        ax.quiver(
            xa[mask],
            ya[mask],
            vx[mask],
            vy[mask],
            angles="xy",
            scale_units="xy",
            scale=33,
            width=0.0020,
            headwidth=3.0,
            headlength=4.0,
            headaxislength=3.5,
            color=base.VECTOR_COLOR,
            alpha=0.68,
            zorder=3,
        )
    starts = base.make_initial_conditions() + [
        np.array([0.24, 0.37, 0.39]),
        np.array([0.34, 0.31, 0.35]),
        np.array([0.48, 0.22, 0.30]),
    ]
    for d0 in starts:
        _, ds = base.euler_run_tiebroken(
            B, Q, b, r, d0, T=case.get("T", 26.0), dt=0.02, gamma=gamma
        )
        xt, yt = base.tca(ds)
        ax.plot(xt, yt, color=base.TRAJ_COLOR, lw=0.68, alpha=0.84, zorder=4)
        base.add_trajectory_arrows(ax, xt, yt, base.TRAJ_COLOR, n_arrows=2)
        x0, y0 = base.tc(d0)
        ax.plot(x0, y0, "o", color=base.IC_EDGE_COLOR, ms=2.7, mfc="none", mew=0.75, zorder=6)
    xs, ys = base.tc(case["d_star"])
    ax.plot(xs, ys, "*", ms=6.5, color=base.C_GOLD, mec=base.C_DARK_GOLD, mew=0.58, zorder=10)
    ax.set_title("(b) Tie-broken dynamics", fontsize=9, pad=1.0)


def main():
    parser = argparse.ArgumentParser(
        description="Generate Figure 1: Best-Response versus tie-broken dynamics."
    )
    parser.add_argument(
        "--outdir", default="build/figures", help="Output directory (default: build/figures)."
    )
    args = parser.parse_args()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    fig = plt.figure(figsize=(7.25, 3.65))
    gs = fig.add_gridspec(1, 2, left=0.025, right=0.975, top=0.985, bottom=0.215, wspace=0.22)
    axs = [fig.add_subplot(gs[0, j]) for j in range(2)]
    plot_best_response(axs[0], case_br)
    add_periodic_inset(axs[0], case_br)
    plot_tiebroken(axs[1], case_tb)
    handles = [
        mpatches.Patch(fc=base.C_LIGHT[0], ec="none", label="Hub 1 selected/optimal"),
        mpatches.Patch(fc=base.C_LIGHT[1], ec="none", label="Hub 2 selected/optimal"),
        mpatches.Patch(fc=base.C_LIGHT[2], ec="none", label="Hub 3 selected/optimal"),
        mpatches.Patch(fc=base.C_TIE12, ec="none", label="Hubs 1 and 2 optimal"),
        Line2D([0], [0], color="#333", ls="--", lw=0.8, label=r"$d_i=b_i$ boundary"),
        Line2D([0], [0], color=base.C_EQSET, lw=2.1, label=r"MFE set $\mathcal{E}$"),
        Line2D([0], [0], color=base.C_PERIODIC, lw=1.6, label="Periodic orbit"),
        Line2D(
            [0],
            [0],
            marker="*",
            color=base.C_GOLD,
            ms=6,
            ls="none",
            mec=base.C_DARK_GOLD,
            mew=0.5,
            label="Tie-broken equilibrium",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=base.IC_EDGE_COLOR,
            ms=3,
            ls="none",
            mfc="none",
            mew=0.8,
            label="Initial conditions",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        fontsize=6.15,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.052),
        columnspacing=0.78,
        handletextpad=0.34,
    )
    out_pdf = os.path.join(outdir, "figure1.pdf")
    out_png = os.path.join(outdir, "figure1.png")
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print("Saved", out_pdf)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
