"""Figure 2. Sustained rest criterion for one sampled game at each size."""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

from design import make_demand

plt.rcParams["pdf.fonttype"] = 42

plt.rcParams.update(
    {
        "font.family": "serif",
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


GAMMA = 0.9
TAU = 4.5e-2
DT = 0.001
EPS_REST = 1e-6


def precompute(B):
    b = B.sum(axis=1)
    Q = B / b[:, None]
    return b, Q


def project_simplex(d):
    d = np.maximum(np.asarray(d, dtype=float), 0.0)
    s = d.sum()
    if s <= 0:
        return np.ones_like(d) / len(d)
    return d / s


def hub_values_and_flows(d, B, Q, b, gamma=GAMMA):
    N = len(d)
    d = np.clip(np.asarray(d, dtype=float), 1e-15, None)
    d = d / d.sum()

    m = np.minimum(1.0, b / d)

    # One factorization gives the scores for every pure hub.
    g = m
    v = -gamma * (1.0 - m)
    base = np.eye(N) - gamma * (m[:, None] * Q)
    zp = np.linalg.solve(base, np.column_stack([g, v]))
    z, p = zp[:, 0], zp[:, 1]
    vals = z / (1.0 + p)

    I = d > b
    surplus = float(np.maximum(d - b, 0.0).sum())
    base_inflow = np.where(I[:, None], B, d[:, None] * Q).sum(axis=0)

    flows = np.zeros((N, N))
    for k in range(N):
        H = base_inflow.copy()
        H[k] += surplus
        flows[k] = H - d

    return vals, flows


def smooth_hub_flow(d, B, Q, b, gamma=GAMMA, tau=TAU):
    vals, flows = hub_values_and_flows(d, B, Q, b, gamma=gamma)

    x = (vals - vals.max()) / tau
    x = np.clip(x, -60.0, 60.0)
    w = np.exp(x)
    w = w / w.sum()

    F = w @ flows
    F = F - F.mean()  # remove roundoff-level mass drift
    return F


def euler_run_with_residual(B, Q, b, d0, T, dt=DT, gamma=GAMMA, tau=TAU):
    d = project_simplex(d0)
    n_steps = int(np.ceil(T / dt))

    ts = np.empty(n_steps + 1)
    residuals = np.empty(n_steps + 1)

    for n in range(n_steps + 1):
        t = min(n * dt, T)
        F = smooth_hub_flow(d, B, Q, b, gamma=gamma, tau=tau)
        ts[n] = t
        residuals[n] = np.linalg.norm(F)

        if n < n_steps:
            h = min(dt, T - t)
            d = project_simplex(d + h * F)

    return ts, residuals, d


def first_sustained_hit_time(ts, y, eps, window_steps):
    count = 0
    for i, yy in enumerate(y):
        if yy <= eps:
            count += 1
            if count >= window_steps:
                return ts[i - window_steps + 1]
        else:
            count = 0
    return np.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="build/figures")
    outdir = parser.parse_args().outdir
    os.makedirs(outdir, exist_ok=True)
    print("Generating convergence figure with rest-residual criterion ...")
    print(f"  R_tau(d)=||F_tau(d)||_2, EPS_REST={EPS_REST:g}, TAU={TAU:g}, DT={DT:g}")

    N_LIST = [4, 5, 10]
    settings = {
        4: dict(T=35.0, seed=1204),
        5: dict(T=35.0, seed=1030),
        10: dict(T=35.0, seed=1020),
    }
    label_map = {4: "a", 5: "b", 10: "c"}
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6.9, 382 / 150),
        gridspec_kw={"wspace": 0.34},
    )

    for ax, N in zip(axes, N_LIST):
        T_end = settings[N]["T"]
        seed = settings[N]["seed"]

        rng = np.random.default_rng(seed)
        B = make_demand(N, rng)
        b, Q = precompute(B)

        rng_ic = np.random.default_rng(5000 + N)
        ics = rng_ic.dirichlet(np.ones(N), 20)

        all_t, all_res, conv_t = [], [], []
        window_steps = max(2, int(round(2.0 / DT)))  # sustained for about two time units

        for d0 in ics:
            ts, res, _ = euler_run_with_residual(B, Q, b, d0, T=T_end, dt=DT, gamma=GAMMA, tau=TAU)
            all_t.append(ts)
            all_res.append(res)
            conv_t.append(first_sustained_hit_time(ts, res, EPS_REST, window_steps))

        n_conv = sum(np.isfinite(t) for t in conv_t)

        for i, (ts, res) in enumerate(zip(all_t, all_res)):
            ax.semilogy(
                ts,
                res,
                color=cmap(0.12 + 0.78 * i / max(1, len(all_t) - 1)),
                lw=0.75,
                alpha=0.80,
            )

        ax.axhline(
            EPS_REST,
            color="#c0392b",
            lw=0.85,
            ls=":",
            zorder=5,
            label=rf"$\varepsilon_{{\rm rest}}=10^{{{int(np.round(np.log10(EPS_REST)))}}}$",
        )

        txt = rf"${n_conv}/{len(conv_t)}$ reach $\varepsilon_{{\rm rest}}$"

        ax.text(
            0.96,
            0.94,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.55, alpha=0.90),
        )

        ax.set_xlim(0, 3.0)

        positive_vals = np.concatenate([r[r > 0] for r in all_res])
        y_min = max(EPS_REST / 3.0, min(positive_vals.min(), EPS_REST) / 2.0)
        y_max = min(1.0, max(0.2, positive_vals.max() * 1.1))
        ax.set_ylim(y_min, y_max)

        ax.set_xlabel(r"Time $t$", labelpad=3)
        if ax is axes[0]:
            ax.set_ylabel(r"$R_\tau(d(t))=\|F_\tau(d(t))\|_2$", labelpad=3)
            ax.legend(
                fontsize=7,
                loc="lower left",
                framealpha=0.88,
                edgecolor="#ccc",
                handlelength=1.35,
                labelspacing=0.25,
            )

        ax.set_title(f"({label_map[N]})  $N={N}$ locations", fontsize=8.5, pad=4)
        ax.tick_params(which="both", top=True, right=True)
        ax.tick_params(which="minor", length=2)

        print(
            f"  N={N}: {n_conv}/{len(conv_t)} trajectories reach EPS_REST; "
            f"max final residual = {max(r[-1] for r in all_res):.3e}"
        )

    fig.suptitle(
        r"Rest residual of smoothed myopic best-response dynamics for " r"$N\in\{4,5,10\}$",
        fontsize=8.7,
        y=1.02,
    )

    out_pdf = os.path.join(outdir, "figure2.pdf")
    out_png = os.path.join(outdir, "figure2.png")
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"Saved {out_pdf}")
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
