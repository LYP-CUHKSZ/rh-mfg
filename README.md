# Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games

Reproduce the figures and numerical tables in *Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games: Convergence, Multiplicity, and Uniqueness*. Figure and table numbers follow the full paper. Figures 1 and 2 also appear in the proceedings paper.

## Setup

Use Python 3.13 and run the commands from the repository root. The scripts generate all inputs from the model parameters and fixed random seeds.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. For a headless machine, set `MPLBACKEND=Agg`.

## Figures and priority orders

| Command | Output |
| --- | --- |
| `python src/figure1.py` | Figure 1, periodic mixing and fixed priority |
| `python src/figure2.py` | Figure 2, softmax rest residuals for 4, 5 and 10 locations |
| `python src/figure3.py` | Figure 3, exploitability of reconstructed policies for 20, 50 and 100 locations |
| `python src/figures45.py` | Figures 4 and 5, three-location phase portraits |
| `python src/verify_tie_orders.py` | Appendix D.3, exact results for the six priority orders |

Plots are saved as PDF and PNG files in `build/figures/`. The priority-order calculation writes `build/tie_orders.json`.

## Numerical tables

```sh
python src/run.py softmax --workers 4
python src/run.py euler --workers 4
```

Each command prints its table and writes one row per trajectory to `build/full/softmax.csv` or `build/full/euler.csv`. Adjust `--workers` to the available cores. To print the tables again from both generated files, run `python src/summarize.py`.

- **Table 3 (Appendix D.5).** LSODA integrates the same 1,200 cases at each of four temperatures. The summary reports maximum exploitability at the endpoint, checks the rest criterion and counts cases with decreasing exploitability.
- **Table 4 (Appendix D.6).** Euler integration uses a step of 0.00001 and lexicographic tie-breaking. The script reconstructs the stationary policy at every iterate in the final window and reports the maximum exploitability for each network size.

For a smaller run, append `--quick` to either table command. This uses two initial populations with unit rewards and writes to `build/quick/`. Each Euler trajectory still requires 3.5 million steps. The complete Table 4 experiment uses 1,200 trajectories.

## Implementation

`src/design.py` specifies the inputs and solver settings for Figure 3 and both tables. Figure 2 uses its own seeds and projected Euler scheme. Figure 3 starts at the first sample where a stationary policy exists for all 60 trajectories.

The Euler scripts use NumPy on all platforms and automatically select a faster C++17 kernel on macOS with the Xcode Command Line Tools. The kernel links to Accelerate and builds in `build/native/`. Pass `--backend python` to `figure3.py` or `run.py euler` to select NumPy explicitly. Floating-point differences can affect hub selection near a tie.
