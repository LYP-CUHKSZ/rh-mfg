"""Reproduce the two study tables from the generated per-trajectory metrics."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import math
from pathlib import Path

from design import DIMENSIONS, TEMPS, EULER_STEP, MATRICES, REGIMES, SOFT, STARTS


def read(path, study):
    dims = DIMENSIONS[study]
    levels, var = (TEMPS, "tau") if study == "softmax" else ((EULER_STEP,), "h")
    cases = defaultdict(dict)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = (
                int(row["n"]),
                int(row["matrix_index"]),
                row["reward_regime"],
                int(row["initial_index"]),
            )
            level = float(row[var])
            if level in cases[key]:
                raise ValueError(f"Duplicate case {key}, {level}")
            if study == "softmax":
                metrics = [float(row[k]) for k in ("max_value_loss", "final_window_max_residual")]
                if str(metrics[1] <= SOFT["rest_tolerance"]) != row["final_window_at_rest"]:
                    raise ValueError(f"Inconsistent rest indicator for {key}, {level}")
            else:
                metrics = [
                    float(row[k])
                    for k in (
                        "final_window_max_exploitability",
                        "final_state_exploitability",
                        "tail_coordinate_range_norm",
                        "max_stationarity_residual",
                    )
                ]
                if metrics[1] > metrics[0] + 1e-12:
                    raise ValueError(f"Endpoint exceeds window maximum for {key}, {level}")
            if not all(math.isfinite(x) and x >= 0 for x in metrics):
                raise ValueError(f"Invalid metrics for {key}, {level}")
            cases[key][level] = metrics
    design = set(product(dims, range(MATRICES), REGIMES, range(STARTS)))
    if cases.keys() != design or any(set(v) != set(levels) for v in cases.values()):
        raise ValueError(f"{path} is not the complete study. Quick runs contain a subset.")
    return cases


def summarize(path, study):
    cases = read(path, study)
    if study == "softmax":
        print("Temperature       Maximum Expl")
        for t in TEMPS:
            print(f"{t:11g} {max(v[t][0] for v in cases.values()):18.4e}")
        passes = sum(
            metrics[1] <= SOFT["rest_tolerance"]
            for row in cases.values()
            for metrics in row.values()
        )
        print(f"Rest criterion satisfied in {passes}/{len(cases)*len(TEMPS)} runs.")
        decreasing = sum(
            all(row[a][0] > row[b][0] for a, b in zip(TEMPS, TEMPS[1:])) for row in cases.values()
        )
        print(f"Loss decreased at all three reductions for {decreasing}/{len(cases)} cases.")
        for key, v in cases.items():
            for t, metrics in v.items():
                if metrics[1] > SOFT["rest_tolerance"]:
                    print(f"Residual above tolerance for {key}, tau={t:g}: {metrics[1]:.9g}")
    else:
        print("  N     Max exploitability")
        for n in DIMENSIONS["euler"]:
            group = [v[EULER_STEP] for key, v in cases.items() if key[0] == n]
            print(f"{n:3d} {max(v[0] for v in group):22.3e}")
        bound = max(v[EULER_STEP][2] for v in cases.values())
        print(f"Upper bound on within-run population variation: {bound:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("build/full"))
    parser.add_argument("--study", choices=["softmax", "euler", "both"], default="both")
    args = parser.parse_args()
    for study in ["softmax", "euler"] if args.study == "both" else [args.study]:
        summarize(args.dir / (study + ".csv"), study)
