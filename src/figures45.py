"""Figures 4 and 5. Equilibrium configurations and two open tie examples."""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

import phase_common as base


def raster_region_fill(ax, case, B, Q, b, r, n=150, xlim=None, ylim=None, zorder=0):
    """Global raster fill replacement to avoid thin triangulation artifacts."""
    gamma = case.get("gamma", base.GAMMA)
    sg = base.simplex_grid(n, boundary=False)
    xg, yg = base.tca(sg)
    if xlim is not None and ylim is not None:
        keep = (xg >= xlim[0]) & (xg <= xlim[1]) & (yg >= ylim[0]) & (yg <= ylim[1])
        sg, xg, yg = sg[keep], xg[keep], yg[keep]

    if case["eq_type"] in ("continuum", "periodic"):
        vals = np.array(
            [base.optimal_region_code(d, B, Q, b, r, gamma=gamma, tol=1e-9) for d in sg], dtype=int
        )
        palette = [base.C_LIGHT[0], base.C_LIGHT[1], base.C_LIGHT[2], base.C_TIE12, base.C_TIE123]
    else:
        vals = np.array([base.best_hub(d, B, Q, b, r, gamma=gamma) for d in sg], dtype=int)
        palette = list(base.C_LIGHT)

    colors = [palette[v] for v in vals]
    # larger squares for zoom insets, smaller for full panels
    if xlim is None:
        size = 9 if n <= 160 else 7
    else:
        size = 8 if n <= 240 else 6
    ax.scatter(xg, yg, c=colors, s=size, marker="s", linewidths=0, zorder=zorder)


def categorical_region_fill_tiebroken(ax, B, Q, b, r, gamma, n=150, xlim=None, ylim=None, zorder=1):
    sg = base.simplex_grid(n, boundary=False)
    xg, yg = base.tca(sg)
    if xlim is not None and ylim is not None:
        keep = (xg >= xlim[0]) & (xg <= xlim[1]) & (yg >= ylim[0]) & (yg <= ylim[1])
        sg, xg, yg = sg[keep], xg[keep], yg[keep]
    vals = np.array([base.tie_broken_selected_hub(d, B, Q, b, r, gamma) for d in sg], dtype=int)
    colors = [base.C_LIGHT[v] for v in vals]
    size = 9 if xlim is None else 7
    ax.scatter(xg, yg, c=colors, s=size, marker="s", linewidths=0, zorder=zorder)


def multiplicity_inset_clean(ax, case):
    B = case["B"]
    r = case["r"]
    gamma = case.get("gamma", base.GAMMA)
    b, Q = base.precompute(B)
    iax = ax.inset_axes([0.062, 0.655, 0.36, 0.245])
    xlim = (0.0855, 0.1285)
    ylim = (-0.0020, 0.0300)

    raster_region_fill(
        iax,
        {"eq_type": "multiplicity", "gamma": gamma},
        B,
        Q,
        b,
        r,
        n=360,
        xlim=xlim,
        ylim=ylim,
        zorder=1,
    )

    ag = base.simplex_grid(160, boundary=False)
    xa, ya = base.tca(ag)
    keep = (xa >= xlim[0]) & (xa <= xlim[1]) & (ya >= ylim[0]) & (ya <= ylim[1])
    ag, xa, ya = ag[keep], xa[keep], ya[keep]
    hubs_a = np.array([base.best_hub(d, B, Q, b, r, gamma=gamma) for d in ag], dtype=int)
    flows = np.array([base.pure_hub_flow(d, B, Q, b, k) for d, k in zip(ag, hubs_a)])
    vx = flows[:, 1] + 0.5 * flows[:, 2]
    vy = flows[:, 2] * base.SQ3o2
    sp = np.hypot(vx, vy)
    vx, vy = vx / (sp + 1e-12), vy / (sp + 1e-12)
    for k in range(3):
        mask = hubs_a == k
        iax.quiver(
            xa[mask],
            ya[mask],
            vx[mask],
            vy[mask],
            angles="xy",
            scale_units="xy",
            scale=430,
            width=0.007,
            headwidth=3.4,
            headlength=4.6,
            headaxislength=4.0,
            color=base.VECTOR_COLOR,
            alpha=0.86,
            zorder=4,
        )

    for d0, ds in base.cached_multiplicity_inset_trajectories(case, B, Q, b, r, gamma):
        xt, yt = base.tca(ds)
        iax.plot(xt, yt, color=base.TRAJ_COLOR, lw=0.78, alpha=0.9, zorder=5)
        x0, y0 = base.tc(d0)
        iax.plot(x0, y0, "o", color=base.IC_EDGE_COLOR, ms=2.2, mfc="none", mew=0.6, zorder=6)

    base.draw_supply_boundaries(iax, b, lw=0.65, alpha=0.7)
    label_offsets = {
        "stable_sliding": (0.0007, -0.004, "S"),
        "unstable_sliding": (0.0007, -0.005, "U"),
        "cell": (0.0005, 0.002, "C"),
    }
    for eq in case["equilibria"]:
        xeq, yeq = base.tc(eq["d"])
        if eq["kind"] == "unstable_sliding":
            iax.plot(
                xeq,
                yeq,
                marker="X",
                ms=3.5,
                color=base.C_UNSTABLE,
                mec="white",
                mew=0.45,
                ls="none",
                zorder=11,
            )
        elif eq["kind"] == "stable_sliding":
            iax.plot(
                xeq,
                yeq,
                marker="D",
                ms=2.5,
                color=base.C_STABLE,
                mec=base.C_DARK_GOLD,
                mew=0.50,
                ls="none",
                zorder=11,
            )
        else:
            iax.plot(
                xeq,
                yeq,
                marker="s",
                ms=2.5,
                color=base.C_STABLE,
                mec=base.C_DARK_GOLD,
                mew=0.50,
                ls="none",
                zorder=11,
            )
        dx, dy, lab = label_offsets[eq["kind"]]
        iax.text(xeq + dx, yeq + dy, lab, fontsize=6.5, weight="bold", zorder=12)

    iax.set_xlim(*xlim)
    iax.set_ylim(*ylim)
    iax.set_xticks([])
    iax.set_yticks([])
    for spine in iax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#555555")


def plot_tiebroken_case(ax, case, panel_label, title):
    B = case["B"]
    r = case["r"]
    gamma = case.get("gamma", base.GAMMA)
    b, Q = base.precompute(B)
    base.draw_simplex(ax)
    categorical_region_fill_tiebroken(ax, B, Q, b, r, gamma, n=150, zorder=1)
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
        ax.plot(xt, yt, color=base.TRAJ_COLOR, lw=0.65, alpha=0.82, zorder=4)
        base.add_trajectory_arrows(ax, xt, yt, base.TRAJ_COLOR, n_arrows=2)
        x0, y0 = base.tc(d0)
        ax.plot(x0, y0, "o", color=base.IC_EDGE_COLOR, ms=2.6, mfc="none", mew=0.75, zorder=6)

    if case["eq_type"] in ("continuum", "periodic"):
        e0, e1 = case["eq_segment"]
        xs = [base.tc(e0)[0], base.tc(e1)[0]]
        ys = [base.tc(e0)[1], base.tc(e1)[1]]
        ax.plot(xs, ys, color=base.C_EQSET, lw=2.2, solid_capstyle="round", zorder=8)
        xe, ye = base.tc(e1)
        ax.plot(xe, ye, "*", ms=6.4, color=base.C_GOLD, mec=base.C_DARK_GOLD, mew=0.58, zorder=10)
    else:
        xs, ys = base.tc(case["d_star"])
        ax.plot(xs, ys, "*", ms=6.4, color=base.C_GOLD, mec=base.C_DARK_GOLD, mew=0.58, zorder=10)

    ax.set_title(f"{panel_label} {title}", fontsize=9, pad=1.0)


def make_fig4(outdir):
    fig = plt.figure(figsize=(10.8, 3.0))
    gs = fig.add_gridspec(1, 4, left=0.02, right=0.985, top=0.93, bottom=0.22, wspace=0.18)
    cases = [
        ("corner", "(a)", "Corner equilibrium"),
        ("sliding", "(b)", "Sliding equilibrium"),
        ("inner", "(c)", "Interior cell equilibrium"),
        ("multiplicity", "(d)", "Multiple equilibria"),
    ]
    for j, (name, panel, title) in enumerate(cases):
        ax = fig.add_subplot(gs[0, j])
        case = base.SCENARIOS[name]
        base.plot_case(ax, case, fill_regions=raster_region_fill, panel_override=panel)
        ax.set_title(f"{panel} {title}", fontsize=9, pad=1.0)
        if name == "multiplicity":
            multiplicity_inset_clean(ax, case)

    handles = [
        mpatches.Patch(fc=base.C_LIGHT[0], ec="none", label="Hub 1 selected/optimal"),
        mpatches.Patch(fc=base.C_LIGHT[1], ec="none", label="Hub 2 selected/optimal"),
        mpatches.Patch(fc=base.C_LIGHT[2], ec="none", label="Hub 3 selected/optimal"),
        mpatches.Patch(fc=base.C_TIE12, ec="none", label="Hubs 1 and 2 optimal"),
        Line2D([0], [0], color="#333", ls="--", lw=0.8, label=r"$d_i=b_i$ boundary"),
        Line2D([0], [0], color=base.TRAJ_COLOR, lw=1.1, label="Trajectory"),
        Line2D(
            [0],
            [0],
            marker="o",
            color=base.IC_EDGE_COLOR,
            ms=3,
            ls="none",
            mfc="none",
            mew=0.8,
            label="Initial condition",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color=base.C_GOLD,
            ms=6,
            ls="none",
            mec=base.C_DARK_GOLD,
            mew=0.5,
            label="Stable equilibrium",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color=base.C_STABLE,
            ms=4,
            ls="none",
            mec=base.C_DARK_GOLD,
            mew=0.5,
            label="Cell equilibrium",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color=base.C_STABLE,
            ms=4,
            ls="none",
            mec=base.C_DARK_GOLD,
            mew=0.5,
            label="Sliding equilibrium",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color=base.C_UNSTABLE,
            ms=4,
            ls="none",
            mec="white",
            mew=0.4,
            label="Unstable equilibrium",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=6.0,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.02),
        columnspacing=0.72,
        handletextpad=0.32,
    )
    pdf = os.path.join(outdir, "figure4.pdf")
    png = os.path.join(outdir, "figure4.png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    print("Saved", pdf)
    print("Saved", png)


def make_fig5(outdir):
    fig = plt.figure(figsize=(7.6, 6.7))
    gs = fig.add_gridspec(
        2, 2, left=0.035, right=0.985, top=0.97, bottom=0.16, wspace=0.18, hspace=0.20
    )

    ax = fig.add_subplot(gs[0, 0])
    base.plot_case(
        ax, base.SCENARIOS["continuum"], fill_regions=raster_region_fill, panel_override="(a)"
    )
    ax.set_title("(a) Best-Response continuum MFE", fontsize=9, pad=1.0)
    ax = fig.add_subplot(gs[0, 1])
    plot_tiebroken_case(ax, base.SCENARIOS["continuum"], "(b)", "Tie-broken continuum primitive")
    ax = fig.add_subplot(gs[1, 0])
    base.plot_case(
        ax, base.SCENARIOS["periodic"], fill_regions=raster_region_fill, panel_override="(c)"
    )
    ax.set_title("(c) Best-Response open-tie cycle", fontsize=9, pad=1.0)
    ax = fig.add_subplot(gs[1, 1])
    plot_tiebroken_case(ax, base.SCENARIOS["periodic"], "(d)", "Tie-broken open-tie primitive")

    handles = [
        mpatches.Patch(fc=base.C_LIGHT[0], ec="none", label="Hub 1 selected/optimal"),
        mpatches.Patch(fc=base.C_LIGHT[1], ec="none", label="Hub 2 selected/optimal"),
        mpatches.Patch(fc=base.C_LIGHT[2], ec="none", label="Hub 3 selected/optimal"),
        mpatches.Patch(fc=base.C_TIE12, ec="none", label="Hubs 1 and 2 optimal"),
        Line2D([0], [0], color="#333", ls="--", lw=0.8, label=r"$d_i=b_i$ boundary"),
        Line2D([0], [0], color=base.C_EQSET, lw=2.1, label=r"MFE set $\mathcal{E}$"),
        Line2D([0], [0], color=base.C_PERIODIC, lw=1.5, label="Periodic orbit"),
        Line2D([0], [0], color=base.TRAJ_COLOR, lw=1.1, label="Trajectory"),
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
            label="Initial condition",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        fontsize=6.1,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.02),
        columnspacing=0.74,
        handletextpad=0.32,
    )
    pdf = os.path.join(outdir, "figure5.pdf")
    png = os.path.join(outdir, "figure5.png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    print("Saved", pdf)
    print("Saved", png)


def main():
    parser = argparse.ArgumentParser(description="Generate Figures 4 and 5 from Appendix D.")
    parser.add_argument(
        "--outdir", default="build/figures", help="Output directory (default: build/figures)."
    )
    args = parser.parse_args()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    make_fig4(outdir)
    make_fig5(outdir)


if __name__ == "__main__":
    main()
