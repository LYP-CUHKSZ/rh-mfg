"""Accelerate the original pure-hub Bellman comparison without smoothing it.

The iteration solves the two systems for the Bellman branch values. A
unique hub is accepted only if algebraic residual error bounds separate its
score from every competing score, including the original tie tolerance. If
this does not succeed, the original dense solve and lexicographic rule apply.
The floating-point bounds include conservative roundoff padding; this is not
an interval-arithmetic certification of the numerical trajectory.
"""

from __future__ import annotations

import numpy as np


class CertifiedHubSolver:
    """Batched original-game hub selection with an exact-dense escape route.

    evaluate(d, force_direct=False) returns (flow, k, scores, z, c), where
    A z = m*r, A c = gamma*(1-m), A = I-gamma*diag(m)*Q, and
    scores = z/(1-c). Arrays z, c, scores and flow have d's (batch, N)
    shape. For accelerated calls, z/c/scores are approximations with sufficient
    accuracy to identify the original unique winning hub; diagnostic value
    calculations must request force_direct=True. N <= 20 uses dense solves.
    """

    def __init__(self, b, q, reward, gamma=0.9, tie_tol=1e-12):
        self.b = np.asarray(b, dtype=float)
        self.q = np.asarray(q, dtype=float)
        self.reward = np.asarray(reward, dtype=float)
        self.gamma = float(gamma)
        self.tie_tol = float(tie_tol)
        self.n = len(self.b)
        if self.q.shape != (self.n, self.n) or self.reward.shape != (self.n,):
            raise ValueError("Inconsistent b, q, reward shapes")
        if not (0 <= self.gamma < 1) or self.tie_tol < 0:
            raise ValueError("Require gamma in [0,1) and nonnegative tie_tol")
        if np.any(self.q < 0) or not np.allclose(self.q.sum(1), 1.0, atol=1e-13, rtol=0):
            raise ValueError("q must be a row-stochastic nonnegative matrix")
        self.eye = np.eye(self.n)
        self.p = self.q.mean(axis=0)
        self.e = self.q - self.p[None, :]
        self.max_row_sum = float(self.q.sum(axis=1).max())
        self.eps = np.finfo(float).eps
        self.x = None
        self.max_iterations = 12

    def _dense(self, m):
        a = self.eye[None, :, :] - self.gamma * m[:, :, None] * self.q[None, :, :]
        rhs = np.stack((m * self.reward, self.gamma * (1.0 - m)), axis=-1)
        zc = np.linalg.solve(a, rhs)
        z, c = zc[:, :, 0], zc[:, :, 1]
        scores = z / (1.0 - c)
        k = np.argmax(scores >= scores.max(axis=1, keepdims=True) - self.tie_tol, axis=1)
        return k, scores, z, c

    def evaluate(self, d, force_direct=False):
        d = np.asarray(d, dtype=float)
        if d.ndim != 2 or d.shape[1] != self.n:
            raise ValueError("d must have shape (batch, N)")
        m = np.minimum(1.0, self.b / np.maximum(d, 1e-300))
        if force_direct or self.n <= 20:
            k, scores, z, c = self._dense(m)
            self.x = np.stack((z, c))
        else:
            k, scores, z, c = self._iterate(m)
        flow = np.minimum(d, self.b) @ self.q - d
        flow[np.arange(len(d)), k] += np.maximum(d - self.b, 0.0).sum(axis=1)
        return flow, k, scores, z, c

    def _iterate(self, m):
        gm = self.gamma * m
        rhs = np.stack((m * self.reward, self.gamma * (1.0 - m)))
        x = rhs.copy() if self.x is None or self.x.shape != rhs.shape else self.x
        preconditioner_denominator = 1.0 - (gm * self.p).sum(axis=1)
        # ||A^-1||_inf <= 1/(1-||gamma*diag(m)*Q||_inf).
        inverse_bound = 1.0 / (1.0 - gm.max(axis=1) * self.max_row_sum)
        certain = np.zeros(len(m), dtype=bool)
        rows = np.arange(len(m))
        for iteration in range(1, self.max_iterations + 1):
            # Q = 1 p^T + E; apply the rank-one inverse analytically.
            v = rhs + gm * (x @ self.e.T)
            x = v + gm * ((v * self.p).sum(axis=-1) / preconditioner_denominator)[..., None]
            if iteration % 2:
                continue
            residual = rhs + gm * (x @ self.q.T) - x
            # A conservative floating-point allowance for the dot products,
            # subsequent additions and stored inputs. Not directed rounding.
            scale = np.abs(rhs).max(axis=-1) + np.abs(x).max(axis=-1)
            padding = (8 * self.n + 64) * self.eps * scale
            error = (np.abs(residual).max(axis=-1) + padding) * inverse_bound
            z, c = x
            ez, ec = error
            denominator = 1.0 - c
            lower_denominator = denominator - ec[:, None]
            valid = np.all(lower_denominator > 0.0, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                scores = z / denominator
                score_error = ez[:, None] / lower_denominator + np.abs(z) * ec[:, None] / (
                    lower_denominator * denominator
                )
            # Additional padding for the score division and bound arithmetic.
            score_error += 32 * self.eps * (1.0 + np.abs(scores))
            low, high = scores - score_error, scores + score_error
            k = np.argmax(scores, axis=1)
            competing_upper = high.copy()
            competing_upper[rows, k] = -np.inf
            certain = valid & (low[rows, k] > competing_upper.max(axis=1) + self.tie_tol)
            if certain.all():
                break
        if not certain.all():
            unresolved = np.flatnonzero(~certain)
            kd, sd, zd, cd = self._dense(m[unresolved])
            k[unresolved] = kd
            scores[unresolved] = sd
            x[0, unresolved] = zd
            x[1, unresolved] = cd
        self.x = x
        return k, scores, x[0], x[1]
