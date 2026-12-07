"""Unsmoothed tie-broken dynamics for Figure 3 and Table 4."""

import platform
import shutil
import subprocess
import warnings

import numpy as np

from certified_hub_solver import CertifiedHubSolver
from design import HARD, EULER_STEP

METRICS = (
    "final_window_max_exploitability",
    "final_state_exploitability",
    "tail_coordinate_range_norm",
    "max_stationarity_residual",
)


def choose_backend(request):
    if request == "python":
        return "python"
    if platform.system() == "Darwin" and shutil.which("clang++"):
        from compiled_hub_kernel import build_library

        try:
            build_library()
            return "native"
        except (OSError, subprocess.CalledProcessError):
            if request == "native":
                raise
            warnings.warn("Compilation failed. Using the NumPy solver.")
    if request == "native":
        raise RuntimeError("The native kernel requires macOS and the Xcode Command Line Tools.")
    return "python"


def integer_steps(duration, h):
    count = round(duration / h)
    if count < 0 or abs(count * h - duration) > 1e-10:
        raise ValueError(f"Duration {duration} must be an integer multiple of {h}")
    return count


def stationary_weights(d, b, q, tolerance):
    """Recover a common repositioning distribution for each population in a batch."""
    inflow = np.minimum(d, b) @ q
    surplus = np.maximum(d - b, 0.0).sum(axis=1, keepdims=True)
    if np.any(surplus <= 0.0):
        raise ArithmeticError("Expected positive unmatched mass")
    raw = (d - inflow) / surplus
    if not np.isfinite(raw).all():
        raise ArithmeticError("Nonfinite repositioning probabilities")
    if raw.min() < -tolerance:
        return None
    weights = np.maximum(raw, 0.0)
    weights /= weights.sum(axis=1, keepdims=True)
    residuals = np.linalg.norm(inflow + surplus * weights - d, axis=1)
    return weights, residuals


def exploitability(weights, scores, z, c):
    """Evaluate the best response and the reconstructed policy using the same two solves."""
    continuation = (weights * z).sum(axis=1) / (1.0 - (weights * c).sum(axis=1))
    gain = c * (scores.max(axis=1) - continuation)[:, None]
    if gain.min() < -1e-9 or not np.isfinite(gain).all():
        raise ArithmeticError("Invalid policy gain")
    return np.maximum(gain.max(axis=1), 0.0)


def portable(b, q, reward, initial, steps, stride, tail_start, h, cfg):
    solver = CertifiedHubSolver(b, q, reward, gamma=cfg["gamma"], tie_tol=cfg["tie_tol"])
    d = initial.copy()
    states = np.empty((steps // stride + 1, *d.shape))
    low = np.full_like(d, np.inf)
    high = np.full_like(d, -np.inf)
    metrics = np.zeros((len(d), len(METRICS)))
    for step in range(steps + 1):
        if step % stride == 0:
            states[step // stride] = d
        if step == steps and tail_start > steps:
            break
        flow, _, scores, z, c = solver.evaluate(d, force_direct=step >= tail_start)
        if step >= tail_start:
            low = np.minimum(low, d)
            high = np.maximum(high, d)
            policy = stationary_weights(d, b, q, cfg["policy_feasibility_tolerance"])
            if policy is None:
                raise ArithmeticError(f"Infeasible policy at step {step}")
            weights, residuals = policy
            loss = exploitability(weights, scores, z, c)
            metrics[:, 0] = np.maximum(metrics[:, 0], loss)
            metrics[:, 3] = np.maximum(metrics[:, 3], residuals)
            if step == steps:
                metrics[:, 1] = loss
                metrics[:, 2] = np.linalg.norm(high - low, axis=1)
                break
        d = d + h * flow
        if not np.isfinite(d).all() or d.min() < -1e-12:
            raise ArithmeticError(f"Invalid Euler population at step {step+1}")
    return states, metrics


def simulate(
    game,
    regime,
    backend,
    *,
    horizon=HARD["horizon"],
    window=HARD["window"],
    sample_dt=HARD["sample_dt"],
):
    """Set window=None to sample a path without evaluating a final interval."""
    B = game["demand"]
    b = B.sum(axis=1)
    q = B / b[:, None]
    reward = np.ones_like(b) if regime == "equal" else game["heterogeneous_reward"]
    steps = integer_steps(horizon, EULER_STEP)
    stride = integer_steps(sample_dt, EULER_STEP)
    if not stride or steps % stride:
        raise ValueError("The sample grid must include both endpoints.")
    tail_start = steps + 1 if window is None else integer_steps(horizon - window, EULER_STEP)
    if backend == "native":
        from compiled_hub_kernel import integrate
    else:
        integrate = portable
    return integrate(
        b, q, reward, game["initial_states"], steps, stride, tail_start, EULER_STEP, HARD
    )


def run_batch(job):
    game, regime, backend = job
    # Table 4 uses every iterate in the final window and needs only endpoint samples.
    _, metrics = simulate(game, regime, backend, sample_dt=HARD["horizon"])
    rows = []
    for index, values in enumerate(metrics):
        row = dict(
            n=game["n"],
            matrix_index=game["matrix_index"],
            reward_regime=regime,
            initial_index=index,
            h=EULER_STEP,
        )
        row.update(zip(METRICS, values))
        rows.append(row)
    return rows
