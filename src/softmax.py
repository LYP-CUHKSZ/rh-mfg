"""Softmax policies and LSODA integration for Table 3."""

import numpy as np
from scipy.integrate import solve_ivp


def quantities(d, b, q, reward, gamma, tau):
    d = np.asarray(d, dtype=float)
    m = np.minimum(1.0, b / np.maximum(d, 1e-15))
    a = np.eye(len(d)) - gamma * m[:, None] * q
    zc = np.linalg.solve(a, np.column_stack((m * reward, gamma * (1.0 - m))))
    z, c = zc[:, 0], zc[:, 1]
    scores = z / (1.0 - c)
    w = np.exp(np.clip((scores - np.max(scores)) / tau, -60.0, 0.0))
    w /= w.sum()
    flow = np.minimum(d, b) @ q + np.maximum(d - b, 0.0).sum() * w - d
    # Remove roundoff-level drift in total population mass.
    flow -= flow.mean()
    return flow, w, z, c, scores, m


def exploitability(d, b, q, reward, gamma, tau):
    _, w, z, c, scores, _ = quantities(d, b, q, reward, gamma, tau)
    vstar = z + c * np.max(scores)
    vpolicy = z + c * (w @ z) / (1.0 - w @ c)
    loss = vstar - vpolicy
    if loss.min() < -2e-9:
        raise ValueError(f"Negative policy value loss: {loss.min()}")
    return float(max(0.0, loss.max()))


def run_one(job):
    inp, regime, tau, ic_index, cfg = job
    n = inp["n"]
    B = np.array(inp["demand"])
    b = B.sum(axis=1)
    q = B / b[:, None]
    reward = np.ones(n) if regime == "equal" else np.array(inp["heterogeneous_reward"])
    d0 = np.array(inp["initial_states"][ic_index])

    def rhs(t, d):
        return quantities(d, b, q, reward, cfg["gamma"], tau)[0]

    ts = np.linspace(0.0, cfg["horizon"], int(round(cfg["horizon"] / cfg["sample_dt"])) + 1)
    sol = solve_ivp(
        rhs,
        (0.0, cfg["horizon"]),
        d0,
        method=cfg["method"],
        rtol=cfg["rtol"],
        atol=cfg["atol"],
        t_eval=ts,
        dense_output=True,
        max_step=cfg.get("max_step") or np.inf,
    )
    if not sol.success or len(sol.t) != len(ts):
        raise RuntimeError(
            f"Solver failed for {n,inp['matrix_index'],regime,tau,ic_index}: {sol.message}"
        )
    window = int(round(cfg["rest_window"] / cfg["sample_dt"])) + 1
    accepted_ts = sol.sol.ts
    final_times = np.unique(
        np.concatenate(
            (ts[-window:], accepted_ts[accepted_ts >= cfg["horizon"] - cfg["rest_window"]])
        )
    )
    final_window_max = float(
        max(np.linalg.norm(rhs(t, d)) for t, d in zip(final_times, sol.sol(final_times).T))
    )
    return dict(
        n=n,
        matrix_index=inp["matrix_index"],
        reward_regime=regime,
        initial_index=ic_index,
        tau=tau,
        max_value_loss=exploitability(sol.y[:, -1], b, q, reward, cfg["gamma"], tau),
        final_window_max_residual=final_window_max,
        final_window_at_rest=final_window_max <= cfg["rest_tolerance"],
    )
