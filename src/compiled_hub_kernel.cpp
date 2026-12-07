// Native implementation of the original hard best-response Euler experiment.
// No fast-math/FMA contraction: build with -ffp-contract=off. All final-window
// Bellman solves use dense LAPACK. Earlier unique winners use residual bounds;
// unresolved winners use the same dense systems and lexicographic tolerance rule.
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double EPS = std::numeric_limits<double>::epsilon();

// NumPy-style pairwise contiguous summation, including its eight accumulators.
double sum(const double *x, int n) {
    if (n < 8) {
        double s = -0.;
        for (int i = 0; i < n; ++i)
            s += x[i];
        return s;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j)
            r[j] = x[j];
        int i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j)
                r[j] += x[i + j];
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i)
            s += x[i];
        return s;
    }
    int half = n / 2;
    half -= half % 8;
    return sum(x, half) + sum(x + half, n - half);
}

struct Solver {
    int n, batch, size;
    double gamma, tolerance, max_row_sum = 0.;
    const double *b, *q, *reward;
    std::vector<double> p, e, gm, rhs, x, v, product, m, matched, surplus, den, inverse, scores,
        flow, inflow, scratch, a, dense_rhs;
    std::vector<int> hubs;
    std::vector<unsigned char> certain;
    std::vector<__CLPK_integer> pivots;
    bool cache = false;
    Solver(int nn, int bb, const double *bv, const double *qq, const double *rr, double g, double t)
        : n(nn), batch(bb), size(nn * bb), gamma(g), tolerance(t), b(bv), q(qq), reward(rr), p(n),
          e(n * n), gm(size), rhs(2 * size), x(2 * size), v(2 * size), product(2 * size), m(size),
          matched(size), surplus(batch), den(batch), inverse(batch), scores(size), flow(size),
          inflow(size), scratch(n), a(n * n), dense_rhs(2 * n), hubs(batch), certain(batch),
          pivots(n) {
        for (int i = 0; i < n; ++i) {
            double row = 0.;
            for (int j = 0; j < n; ++j) {
                p[j] += q[i * n + j] / n;
                row += q[i * n + j];
            }
            max_row_sum = std::max(max_row_sum, row);
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                e[i * n + j] = q[i * n + j] - p[j];
    }
    void multiply(const double *left, const double *right, double *out, bool transpose,
                  int rows = 0) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, transpose ? CblasTrans : CblasNoTrans,
                    rows ? rows : batch, n, n, 1., left, n, right, n, 0., out, n);
    }
    // Solve the two Bellman systems with one factorization and break ties by index.
    void dense(int t) {
        const int off = t * n;
        for (int i = 0; i < n; ++i) {
            dense_rhs[i] = rhs[off + i];
            dense_rhs[n + i] = rhs[size + off + i];
            for (int j = 0; j < n; ++j)
                a[i + j * n] = (i == j ? 1. : 0.) - gm[off + i] * q[i * n + j];
        }
        __CLPK_integer nn = n, nrhs = 2, info = 0;
        dgesv_(&nn, &nrhs, a.data(), &nn, pivots.data(), dense_rhs.data(), &nn, &info);
        if (info)
            throw std::runtime_error("LAPACK dgesv failed");
        double maximum = -INF;
        for (int i = 0; i < n; ++i) {
            x[off + i] = dense_rhs[i];
            x[size + off + i] = dense_rhs[n + i];
            scores[off + i] = dense_rhs[i] / (1. - dense_rhs[n + i]);
            if (!std::isfinite(scores[off + i]) || !std::isfinite(dense_rhs[i]) ||
                !std::isfinite(dense_rhs[n + i]))
                throw std::runtime_error("Nonfinite dense Bellman solve");
            maximum = std::max(maximum, scores[off + i]);
        }
        hubs[t] = 0;
        while (hubs[t] + 1 < n && scores[off + hubs[t]] < maximum - tolerance)
            ++hubs[t];
    }
    void evaluate(const double *d, bool force_direct) {

        for (int t = 0; t < batch; ++t) {
            int off = t * n;
            double maxgm = 0.;
            for (int i = 0; i < n; ++i) {
                int j = off + i;
                m[j] = std::min(1., b[i] / std::max(d[j], 1e-300));
                gm[j] = gamma * m[j];
                rhs[j] = m[j] * reward[i];
                rhs[size + j] = gamma * (1. - m[j]);
                matched[j] = std::min(d[j], b[i]);
                scratch[i] = std::max(d[j] - b[i], 0.);
                maxgm = std::max(maxgm, gm[j]);
            }
            surplus[t] = sum(scratch.data(), n);
            for (int i = 0; i < n; ++i)
                scratch[i] = gm[off + i] * p[i];
            den[t] = 1. - sum(scratch.data(), n);
            inverse[t] = 1. / (1. - maxgm * max_row_sum);
        }
        if (force_direct) {
            for (int t = 0; t < batch; ++t)
                dense(t);
        } else {
            // Split Q into its rank-one row average and a remainder. Stop only
            // when the residual error intervals separate the winning hub.
            if (!cache)
                x = rhs;
            std::fill(certain.begin(), certain.end(), 0);
            for (int it = 1; it <= 12; ++it) {
                multiply(x.data(), e.data(), product.data(), true, 2 * batch);
                for (int z = 0; z < 2; ++z)
                    for (int t = 0; t < batch; ++t) {
                        int off = t * n, idx = z * size + off;
                        for (int i = 0; i < n; ++i) {
                            v[idx + i] = rhs[idx + i] + gm[off + i] * product[idx + i];
                            scratch[i] = v[idx + i] * p[i];
                        }
                        double scalar = sum(scratch.data(), n) / den[t];
                        for (int i = 0; i < n; ++i)
                            v[idx + i] += gm[off + i] * scalar;
                    }
                x.swap(v);
                if (it % 2)
                    continue;
                multiply(x.data(), q, product.data(), true, 2 * batch);
                bool all = true;
                for (int t = 0; t < batch; ++t) {
                    int off = t * n;
                    double error[2];
                    for (int z = 0; z < 2; ++z) {
                        int idx = z * size + off;
                        double residual = 0., rhsmax = 0., xmax = 0.;
                        for (int i = 0; i < n; ++i) {
                            residual = std::max(
                                residual, std::abs((rhs[idx + i] + gm[off + i] * product[idx + i]) -
                                                   x[idx + i]));
                            rhsmax = std::max(rhsmax, std::abs(rhs[idx + i]));
                            xmax = std::max(xmax, std::abs(x[idx + i]));
                        }
                        error[z] = (residual + (8 * n + 64) * EPS * (rhsmax + xmax)) * inverse[t];
                    }
                    int k = 0;
                    for (int i = 0; i < n; ++i) {
                        scores[off + i] = x[off + i] / (1. - x[size + off + i]);
                        if (scores[off + i] > scores[off + k])
                            k = i;
                    }
                    double lower = -INF, other = -INF;
                    bool valid = true;
                    for (int i = 0; i < n; ++i) {
                        double dd = 1. - x[size + off + i], dl = dd - error[1];
                        if (!(dl > 0.)) {
                            valid = false;
                            break;
                        }
                        double ee = error[0] / dl + std::abs(x[off + i]) * error[1] / (dl * dd) +
                                    32 * EPS * (1. + std::abs(scores[off + i]));
                        if (i == k)
                            lower = scores[off + i] - ee;
                        else
                            other = std::max(other, scores[off + i] + ee);
                    }
                    certain[t] = valid && lower > other + tolerance;
                    hubs[t] = k;
                    all = all && certain[t];
                }
                if (all)
                    break;
            }
            for (int t = 0; t < batch; ++t)
                if (!certain[t]) {
                    dense(t);
                }
        }
        cache = true;
        multiply(matched.data(), q, inflow.data(), false);
        for (int t = 0; t < batch; ++t) {
            for (int i = 0; i < n; ++i) {
                flow[t * n + i] = inflow[t * n + i] - d[t * n + i];
                if (!std::isfinite(flow[t * n + i]))
                    throw std::runtime_error("Nonfinite population flow");
            }
            flow[t * n + hubs[t]] += surplus[t];
        }
    }
};

} // namespace

// Samples have shape (steps / stride + 1, batch, n).
// Each member of the batch accumulates a row of four final-window diagnostics.
extern "C" int integrate(int n, int batch, int steps, int stride, int tail_start, double h,
                         double gamma, double tolerance, double policy_tolerance, const double *b,
                         const double *q, const double *reward, const double *initial,
                         double *states, double *metrics, char *error, int error_length) {
    try {
        const int size = n * batch;
        Solver solver(n, batch, b, q, reward, gamma, tolerance);
        std::vector<double> d(initial, initial + size);
        std::vector<double> low(size, INF), high(size, -INF), weights(n), scratch(n), scratch2(n);
        std::fill(metrics, metrics + 4 * batch, 0.);
        for (int step = 0; step <= steps; ++step) {
            if (step % stride == 0)
                std::copy(d.begin(), d.end(), states + (step / stride) * size);
            if (step == steps && tail_start > steps)
                break;
            solver.evaluate(d.data(), step >= tail_start);
            if (step >= tail_start) {
                for (int t = 0; t < batch; ++t) {
                    int off = t * n;
                    double *row = metrics + 4 * t;
                    if (!(solver.surplus[t] > 0.))
                        throw std::runtime_error("Invalid unmatched mass");
                    // Recover the common stationary policy from population balance.
                    for (int i = 0; i < n; ++i) {
                        int j = off + i;
                        low[j] = std::min(low[j], d[j]);
                        high[j] = std::max(high[j], d[j]);
                        double raw = (d[j] - solver.inflow[j]) / solver.surplus[t];
                        if (!std::isfinite(raw) || raw < -policy_tolerance)
                            throw std::runtime_error("Infeasible policy in the final window");
                        weights[i] = std::max(raw, 0.);
                    }
                    double total = sum(weights.data(), n);
                    for (int i = 0; i < n; ++i) {
                        weights[i] /= total;
                        double residual =
                            solver.inflow[off + i] + solver.surplus[t] * weights[i] - d[off + i];
                        scratch[i] = residual * residual;
                    }
                    row[3] = std::max(row[3], std::sqrt(sum(scratch.data(), n)));
                    // The two halves of x hold the Bellman solutions z and c.
                    for (int i = 0; i < n; ++i) {
                        scratch[i] = weights[i] * solver.x[off + i];
                        scratch2[i] = weights[i] * solver.x[size + off + i];
                    }
                    double scalar = sum(scratch.data(), n) / (1. - sum(scratch2.data(), n));
                    double best = *std::max_element(solver.scores.begin() + off,
                                                    solver.scores.begin() + off + n);
                    double loss = 0.;
                    for (int i = 0; i < n; ++i) {
                        double gain = solver.x[size + off + i] * (best - scalar);
                        if (gain < -1e-9 || !std::isfinite(gain))
                            throw std::runtime_error("Invalid policy gain");
                        loss = std::max(loss, gain);
                    }
                    row[0] = std::max(row[0], loss);
                    if (step == steps) {
                        row[1] = loss;
                        for (int i = 0; i < n; ++i) {
                            double range = high[off + i] - low[off + i];
                            scratch[i] = range * range;
                        }
                        row[2] = std::sqrt(sum(scratch.data(), n));
                    }
                }
            }
            if (step == steps)
                break;
            for (int j = 0; j < size; ++j) {
                d[j] += h * solver.flow[j];
                if (!std::isfinite(d[j]) || d[j] < -1e-12)
                    throw std::runtime_error("Invalid Euler population");
            }
        }
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, error_length, "%s", ex.what());
        return 1;
    }
}
