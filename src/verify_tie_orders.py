"""Certify tie-order dependence for Appendix D.3 using exact rational arithmetic."""

from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
import json


def solve_linear(matrix, rhs):
    aug = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for col in range(len(rhs)):
        pivot = next(row for row in range(col, len(rhs)) if aug[row][col])
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [value / scale for value in aug[col]]
        for row in range(len(rhs)):
            if row != col:
                scale = aug[row][col]
                aug[row] = [x - scale * y for x, y in zip(aug[row], aug[col])]
    return [row[-1] for row in aug]


def poly_add(*polynomials):
    out = [F(0)] * max(map(len, polynomials))
    for p in polynomials:
        for i, value in enumerate(p):
            out[i] += value
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_scale(p, scale):
    return [scale * value for value in p]


def poly_mul(p, q):
    out = [F(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i + j] += x * y
    return poly_add(out)


def exact(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {key: exact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [exact(item) for item in value]
    return value


def matvec(matrix, vector):
    return [sum(x * y for x, y in zip(row, vector)) for row in matrix]


def main():
    gamma = F(9, 10)
    demand = [
        [F(9, 50), F(7, 100), F(1, 4)],
        [F(9, 100), F(4, 25), F(1, 4)],
        [F(1, 20), F(3, 20), F(1, 10)],
    ]
    rewards = [F(1)] * 3
    b = [sum(row) for row in demand]
    q = [[value / total for value in row] for row, total in zip(demand, b)]
    assert b == [F(1, 2), F(1, 2), F(3, 10)]
    assert all(value > 0 for row in demand for value in row)

    def branch(population, hub):
        m = [min(F(1), bi / di) if di else F(1) for bi, di in zip(b, population)]
        transition = [
            [m[i] * q[i][j] + (1 - m[i]) * (j == hub) for j in range(3)] for i in range(3)
        ]
        matrix = [[F(i == j) - gamma * transition[i][j] for j in range(3)] for i in range(3)]
        values = solve_linear(matrix, [m[i] * rewards[i] for i in range(3)])
        velocity = [
            sum(population[i] * transition[i][j] for i in range(3)) - population[j]
            for j in range(3)
        ]
        return values, velocity

    # On R_{3}: m=(1,1,s), s=b3/d3 in (0,1). Verify the rational
    # Bellman solution identically by clearing its positive denominator.
    m_poly = [[F(1)], [F(1)], [F(0), F(1)]]
    denom = [F(29), F(-6)]
    v_num = [[F(200), F(30)], [F(200), F(30)], [F(180), F(50)]]
    residuals = []
    for i in range(3):
        qv = poly_add(*(poly_scale(v_num[j], q[i][j]) for j in range(3)))
        unmatched = poly_add([F(1)], poly_scale(m_poly[i], -1))
        residual = poly_add(
            v_num[i],
            poly_scale(poly_mul(m_poly[i], denom), -rewards[i]),
            poly_scale(poly_mul(m_poly[i], qv), -gamma),
            poly_scale(poly_mul(unmatched, v_num[0]), -gamma),
        )
        assert residual == [0]
        residuals.append(residual)
    # V1-V3=20(1-s)/(29-6s)>0 for 0<s<1, while V1=V2.
    gap_numerator = poly_add(v_num[0], poly_scale(v_num[2], -1))
    assert gap_numerator == [20, -20]

    def supply_region_affine_extension(x, z, hub):
        """Algebraic extension of the R_{3} field, with chart (d1,d3)."""
        d = [x, 1 - x - z, z]
        matched = [x, 1 - x - z, b[2]]
        return [
            sum(matched[i] * q[i][j] for i in range(3)) + (z - b[2]) * (j == hub) - d[j]
            for j in range(3)
        ]

    fields = {}
    for hub in (0, 1):
        at_zero = supply_region_affine_extension(F(0), F(0), hub)
        x_unit = supply_region_affine_extension(F(1), F(0), hub)
        z_unit = supply_region_affine_extension(F(0), F(1), hub)
        matrix = [[x_unit[j] - at_zero[j], z_unit[j] - at_zero[j]] for j in (0, 2)]
        offset = [at_zero[j] for j in (0, 2)]
        assert matrix[0][0] == F(-41, 50)
        assert matrix[1] == [0, F(-3, 2)]
        assert offset[1] == F(3, 5)
        fields[hub + 1] = {"matrix": matrix, "offset": offset}
    assert fields[1] == {
        "matrix": [[F(-41, 50), F(41, 50)], [F(0), F(-3, 2)]],
        "offset": [F(-7, 100), F(3, 5)],
    }
    assert fields[2] == {
        "matrix": [[F(-41, 50), F(-9, 50)], [F(0), F(-3, 2)]],
        "offset": [F(23, 100), F(3, 5)],
    }

    # A common, closed, positively invariant rectangle strictly within R_{3}.
    x_bounds = [F(3, 20), F(7, 20)]
    z_bounds = [F(3, 8), F(17, 40)]
    corners = [[x, 1 - x - z, z] for x, z in product(x_bounds, z_bounds)]
    assert all(all(di > 0 for di in d) and sum(d) == 1 for d in corners)
    supply_margins = [
        min(b[0] - d[0] for d in corners),
        min(b[1] - d[1] for d in corners),
        min(d[2] - b[2] for d in corners),
    ]
    assert all(margin > 0 for margin in supply_margins)
    s_bounds = [b[2] / z_bounds[1], b[2] / z_bounds[0]]
    assert s_bounds == [F(12, 17), F(4, 5)]
    denom_min = 29 - 6 * s_bounds[1]
    # The derivative of 20(1-s)/(29-6s) has numerator -460.
    assert -20 * 29 + 6 * 20 == -460
    gap_min = 20 * (1 - s_bounds[1]) / denom_min
    assert gap_min == F(20, 121)

    face_checks = {}
    for hub in (0, 1):
        left = min(supply_region_affine_extension(x_bounds[0], z, hub)[0] for z in z_bounds)
        right = max(supply_region_affine_extension(x_bounds[1], z, hub)[0] for z in z_bounds)
        bottom = min(supply_region_affine_extension(x, z_bounds[0], hub)[2] for x in x_bounds)
        top = max(supply_region_affine_extension(x, z_bounds[1], hub)[2] for x in x_bounds)
        assert left > 0 and right < 0 and bottom > 0 and top < 0
        face_checks[hub + 1] = {
            "left_dx_min": left,
            "right_dx_max": right,
            "bottom_dz_min": bottom,
            "top_dz_max": top,
        }
        for d in corners:
            values, velocity = branch(d, hub)
            assert values[0] == values[1] > values[2]
            assert velocity == supply_region_affine_extension(d[0], d[2], hub)

    endpoints = {1: [F(129, 410), F(117, 410), F(2, 5)], 2: [F(79, 410), F(167, 410), F(2, 5)]}
    starts = {
        "on_mfe_segment": [F(1, 4), F(7, 20), F(2, 5)],
        "off_mfe_segment": [F(1, 4), F(17, 50), F(41, 100)],
    }
    # Include corners and center for reproducible paired phase-portrait traces.
    for i, d in enumerate(corners, 1):
        starts[f"rectangle_corner_{i}"] = d
    starts["rectangle_center"] = [F(1, 4), F(7, 20), F(2, 5)]
    a, c_rate = F(41, 50), F(3, 2)
    orders = []
    for priority in permutations((1, 2, 3)):
        hub = next(item for item in priority if item in (1, 2))
        endpoint = endpoints[hub]
        matrix, offset = fields[hub]["matrix"], fields[hub]["offset"]
        stationary = [v + b0 for v, b0 in zip(matvec(matrix, [endpoint[0], endpoint[2]]), offset)]
        assert stationary == [0, 0]
        _, endpoint_velocity = branch(endpoint, hub - 1)
        assert endpoint_velocity == [0, 0, 0]
        traces = {}
        for label, d0 in starts.items():
            assert x_bounds[0] <= d0[0] <= x_bounds[1]
            assert z_bounds[0] <= d0[2] <= z_bounds[1]
            dz, dx = d0[2] - endpoint[2], d0[0] - endpoint[0]
            cross = matrix[0][1] * dz / (c_rate - a)
            slow = [dx + cross, -dx - cross, F(0)]
            fast = [-cross, cross - dz, dz]
            assert [endpoint[i] + slow[i] + fast[i] for i in range(3)] == d0
            for coeff, rate in ((slow, a), (fast, c_rate)):
                chart_coeff = [coeff[0], coeff[2]]
                assert matvec(matrix, chart_coeff) == [-rate * value for value in chart_coeff]
            traces[label] = {
                "initial_population": d0,
                "constant": endpoint,
                "exp_minus_41_over_50_t": slow,
                "exp_minus_3_over_2_t": fast,
            }
        orders.append(
            {
                "priority_order_1_based": priority,
                "selected_hub_1_based": hub,
                "limit": endpoint,
                "affine_chart": fields[hub],
                "trajectories": traces,
            }
        )

    segment_bounds = [F(79, 410), F(129, 410)]
    # u(x)=41x/5-79/50 is the hub-1 mixing weight making the velocity zero.
    for x, weight in zip(segment_bounds, (F(0), F(1))):
        assert F(41, 5) * x - F(79, 50) == weight
        assert x_bounds[0] < x < x_bounds[1]
    # The affine mixture identity holds for every x on the segment.
    segment_f2_x = [F(79, 500), F(-41, 50)]
    segment_hub1_weight = [F(-79, 50), F(41, 5)]
    segment_mixed_x_residual = poly_add(segment_f2_x, poly_scale(segment_hub1_weight, F(1, 10)))
    assert segment_mixed_x_residual == [0]
    values_on_segment = [branch(starts["on_mfe_segment"], hub)[0] for hub in range(3)]
    assert [values_on_segment[hub][hub] for hub in range(3)] == [F(445, 49), F(445, 49), F(69, 8)]
    assert values_on_segment[0] == [F(445, 49), F(445, 49), F(435, 49)]

    output = {
        "demand_matrix": demand,
        "demand_row_sums": b,
        "destination_matrix": q,
        "rewards": rewards,
        "discount": gamma,
        "open_supply_region": "d1<1/2, d2<1/2, d3>3/10, d1+d2+d3=1, di>0",
        "universal_bellman_certificate": {
            "variable": "s=(3/10)/d3, 0<s<1",
            "denominator_coefficients_ascending": denom,
            "value_numerator_coefficients_ascending": v_num,
            "cleared_bellman_residual_polynomials": residuals,
            "optimal_hubs_1_based": [1, 2],
            "V1_minus_V3_numerator": gap_numerator,
        },
        "common_invariant_basin_subset": {
            "chart": "x=d1, z=d3, d2=1-x-z",
            "x_bounds": x_bounds,
            "z_bounds": z_bounds,
            "corners_population": corners,
            "area_in_x_z_chart": (x_bounds[1] - x_bounds[0]) * (z_bounds[1] - z_bounds[0]),
            "area_in_embedded_simplex": "sqrt(3)/100",
            "fraction_of_total_simplex_area": F(1, 50),
            "strict_supply_margins_b1_minus_d1_b2_minus_d2_d3_minus_b3": supply_margins,
            "matching_probability_s_bounds": s_bounds,
            "bellman_denominator_min": denom_min,
            "optimal_value_gap_V1_minus_V3_min": gap_min,
            "strict_inward_face_checks": face_checks,
        },
        "affine_fields_in_x_z_chart": fields,
        "decay_rates": [a, c_rate],
        "trajectory_encoding": "d(t)=constant + exp_minus_41_over_50_t * exp(-41*t/50) + exp_minus_3_over_2_t * exp(-3*t/2). Each coefficient is a 3-vector in population coordinates.",
        "orders": orders,
        "distinct_limits": endpoints,
        "limit_difference_hub1_minus_hub2": [endpoints[1][i] - endpoints[2][i] for i in range(3)],
        "limit_l1_distance": F(10, 41),
        "limit_total_variation_distance": F(5, 41),
        "limit_l2_distance": "5*sqrt(2)/41",
        "mfe_segment": {
            "parameterization": "(x,3/5-x,2/5)",
            "x_bounds": segment_bounds,
            "stationary_hub1_mixing_weight": "41*x/5-79/50",
            "mixed_velocity_x_residual_polynomial": segment_mixed_x_residual,
            "branch_self_values": [values_on_segment[hub][hub] for hub in range(3)],
            "optimal_value_vector": values_on_segment[0],
        },
    }
    destination = Path("build")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "tie_orders.json").write_text(
        json.dumps(exact(output), indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Verified the Bellman identities, invariant rectangle and trajectories for all six orders."
    )
    print(f"Wrote {destination / 'tie_orders.json'}")


if __name__ == "__main__":
    main()
