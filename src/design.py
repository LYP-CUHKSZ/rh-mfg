"""Experimental design and deterministic inputs for Figure 3 and Tables 3 and 4."""

import numpy as np

DIMENSIONS = {"softmax": (4, 5, 10), "euler": (20, 50, 100)}
MATRICES = 10
STARTS = 20
MASTER_SEED = 20261026
TEMPS = (0.1, 0.01, 0.001, 0.0001)
EULER_STEP = 1e-5
REGIMES = ("equal", "heterogeneous")
SOFT = dict(
    gamma=0.9,
    horizon=35.0,
    sample_dt=0.05,
    rest_window=2.0,
    rest_tolerance=1e-6,
    method="LSODA",
    rtol=1e-10,
    atol=1e-12,
    max_step=0.05,
)
HARD = dict(
    gamma=0.9,
    horizon=35.0,
    sample_dt=0.05,
    window=2.0,
    tie_tol=1e-12,
    policy_feasibility_tolerance=1e-10,
)


def make_demand(n, rng):
    B = rng.uniform(0.02, 0.11, (n, n))
    np.fill_diagonal(B, rng.uniform(0.015, 0.04, n))
    B += 0.015
    return B * (0.5 / B.sum())


def make_inputs(dimensions, nmat=MATRICES, nic=STARTS):
    """Use independent streams for demand, initial populations and rewards."""
    output = []
    for n in dimensions:
        for matrix_index in range(nmat):
            key = [MASTER_SEED, n, matrix_index]
            demand_rng = np.random.default_rng(np.random.SeedSequence(key + [0]))
            ic_rng = np.random.default_rng(np.random.SeedSequence(key + [1]))
            reward_rng = np.random.default_rng(np.random.SeedSequence(key + [2]))
            heterogeneous_reward = reward_rng.uniform(0.5, 1.5, n)
            heterogeneous_reward /= heterogeneous_reward.mean()
            output.append(
                dict(
                    n=n,
                    matrix_index=matrix_index,
                    demand=make_demand(n, demand_rng),
                    initial_states=ic_rng.dirichlet(np.ones(n), nic),
                    heterogeneous_reward=heterogeneous_reward,
                )
            )
    return output
