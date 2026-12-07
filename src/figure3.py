"""Figure 3. Exploitability of the policies that keep sampled populations fixed."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from certified_hub_solver import CertifiedHubSolver
from design import DIMENSIONS, HARD, make_inputs
from euler import choose_backend, exploitability, simulate, stationary_weights

DIMS = DIMENSIONS["euler"]
END = 3.0


def curves(backend="auto"):
    backend = choose_backend(backend)
    dt = HARD["sample_dt"]
    times = np.arange(round(END / dt) + 1) * dt
    series = {}
    for game in make_inputs(DIMS, nmat=1):
        n = game["n"]
        print(f"Simulating N={n} ({backend})", flush=True)
        states, _ = simulate(game, "equal", backend, horizon=END, window=None)
        np.testing.assert_allclose(states.sum(axis=2), 1.0, rtol=0.0, atol=4e-12)
        b = game["demand"].sum(axis=1)
        q = game["demand"] / b[:, None]
        solver = CertifiedHubSolver(b, q, np.ones(n), gamma=HARD["gamma"], tie_tol=HARD["tie_tol"])
        gains = np.full(states.shape[:2], np.nan)
        for i, d in enumerate(states):
            policy = stationary_weights(d, b, q, HARD["policy_feasibility_tolerance"])
            if policy is None:
                continue
            weights, residuals = policy
            if residuals.max() > 1e-9:
                raise ArithmeticError("Reconstructed policy does not preserve the population.")
            _, _, scores, z, c = solver.evaluate(d, force_direct=True)
            gains[i] = exploitability(weights, scores, z, c)
        series[n] = gains

    # All panels start at the first sample feasible on every trajectory.
    common = np.isfinite(np.column_stack(list(series.values()))).all(axis=1)
    if not common.any():
        raise ArithmeticError("No common feasible sample.")
    first = int(common.argmax())
    if not common[first:].all():
        raise ArithmeticError("A later sample has an infeasible policy.")
    return times[first:], {n: values[first:] for n, values in series.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("build/figures"))
    parser.add_argument("--backend", choices=("auto", "python", "native"), default="auto")
    args = parser.parse_args()
    args.outdir.mkdir(exist_ok=True, parents=True)
    t, series = curves(args.backend)
    start = t[0]
    style = {
        "font.family": "serif",
        "font.size": 10.5,
        "mathtext.fontset": "stix",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.65,
        "path.simplify": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        cmap = plt.get_cmap("viridis")
        fig, axes = plt.subplots(
            1, 3, sharey=True, figsize=(5.07, 2.05), gridspec_kw={"wspace": 0.27}
        )
        for ax, letter, n in zip(axes, "abc", DIMS):
            for j, y in enumerate(series[n].T):
                ax.plot(t, y, lw=0.58, alpha=0.82, color=cmap(0.12 + 0.76 * j / 19))
            ax.set_yscale("log")
            ax.set_ylim(4e-5, 4)
            ax.set_yticks(10.0 ** np.arange(-4, 1))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks([start, 1, 2, END], [f"{start:g}", "1", "2", "3"])
            ax.set_xlim(start, END)
            ax.tick_params(which="both", top=True, right=True, pad=2, length=2.4)
            ax.tick_params(which="minor", length=1.15, width=0.34)
            ax.set_xlabel("Time $t$", fontsize=9, labelpad=1.5)
            ax.set_title(f"({letter})  $N={n}$", fontsize=9.5, pad=3.5)
            print(f"N={n}: largest exploitability at t=3 {series[n][-1].max():.9g}")
        axes[0].set_ylabel("Exploitability", fontsize=8.7, labelpad=2)
        fig.savefig(
            args.outdir / "figure3.pdf",
            bbox_inches="tight",
            pad_inches=0.05,
            metadata={"CreationDate": None, "ModDate": None},
        )
        fig.savefig(args.outdir / "figure3.png", dpi=420, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)


if __name__ == "__main__":
    main()
