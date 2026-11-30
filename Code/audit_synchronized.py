"""Compare unilateral deviations from two reduced investment rules on one full grid.

Use Python with NumPy and SciPy. Run from this directory with
python audit_synchronized.py --output synchronized_deviations.json
Pass --capital-nodes 40 to repeat the test with the refined individual-stock grids.
The synchronized policy is lifted as u_i(k_1,k_2,k_3,x) = u_D(k_i,x).
"""
import argparse
import json
from pathlib import Path

import numpy as np

import compare_cournot_models as reduced
import refine_capital as refinement
import verify_projected_policy as full


def audit_profile(grid, flow, actions, static_error):
    own, rival1, rival2, intercept = grid.coords
    k, _, _, demand = grid.axes
    spacing = k[1] - k[0]
    rival_drifts = [actions[1] - full.DELTA*rival1, actions[2] - full.DELTA*rival2]
    # Rivals continue responding to each new state, including after a deviation.
    other_matrix = grid.discounted_generator([np.zeros_like(own), *rival_drifts])

    def matrix(action):
        return other_matrix + reduced.drift_matrix(action - full.DELTA*own, spacing, 0)

    def residual(operator, action, values):
        return float(np.max(np.abs(operator @ values.ravel() - (flow-full.cost(action)).ravel())))

    policy_matrix = matrix(actions[0])
    policy_value = full.evaluate(policy_matrix, flow-full.cost(actions[0]), flow/full.R)
    policy_error = residual(policy_matrix, actions[0], policy_value)
    best_value = policy_value
    best = full.optimal_action(best_value, own, spacing)
    for step in range(1, 61):
        best_value = full.evaluate(matrix(best), flow-full.cost(best), best_value)
        best = full.optimal_action(best_value, own, spacing)
        best_error = residual(matrix(best), best, best_value)
        if best_error < 1e-8:
            break
    else:
        raise ArithmeticError("Unilateral policy improvement failed its residual criterion.")

    gains = best_value - policy_value
    flow_error = full.flow_error_bound([own, rival1, rival2], intercept, static_error)
    gain_error = (best_error + policy_error + 2*flow_error)/full.R
    lower_profile_value = policy_value - (policy_error + flow_error)/full.R
    if np.min(lower_profile_value) <= 0:
        raise ArithmeticError("Percentage gains require positive profile values.")
    if np.min(gains) < -gain_error:
        raise ArithmeticError("Negative deviation gain exceeds the numerical error bound.")

    def record(index):
        value = float(policy_value[index])
        gain = float(gains[index])
        return {"state": [float(coord[index]) for coord in grid.coords], "profile_value": value,
                "best_response_value": float(best_value[index]), "gain": gain,
                "prescribed_investment": float(actions[0][index]), "best_response_investment": float(best[index]),
                "percent_gain_over_profile": 100*gain/value, "annualized_gain": full.R*gain,
                "annualized_profile_value": full.R*value}

    maximum = np.unravel_index(np.argmax(gains), grid.shape)
    interior = gains[1:-1, 1:-1, 1:-1, 1:-1]
    inside = tuple(i+1 for i in np.unravel_index(np.argmax(interior), interior.shape))
    indices = np.arange(len(k))
    diagonal = gains[indices, indices, indices, :]
    ki, di = np.unravel_index(np.argmax(diagonal), diagonal.shape)
    relative = np.unravel_index(np.argmax(gains/policy_value), grid.shape)
    # Nearest genuine grid node to the low-stock, central-demand comparison in Table 1.
    sample_k = np.argmin(np.abs(k-1.))
    sample_x = np.argmin(np.abs(demand-10.))
    return {"all_states_max": record(maximum), "interior_states_max": record(inside),
            "equal_initial_stocks_max": record((ki, ki, ki, di)),
            "max_pointwise_percent_gain": record(relative),
            "common_interior_equal_stock_node": record((sample_k, sample_k, sample_k, sample_x)),
            "minimum_gain": float(np.min(gains)),
            "minimum_profile_value": float(np.min(policy_value)),
            "uniform_percent_gain_upper_bound_including_static_roots":
                float(100*np.max((gains+gain_error)/lower_profile_value)),
            "policy_evaluation_residual": policy_error, "best_response_residual": best_error,
            "gain_error_bound_including_static_roots": gain_error,
            "best_response_improvement_steps": step}


def run(capital_nodes=20):
    with refinement.model_parameters(capital_nodes, full.GAMMA):
        k, demand = reduced.CAPITAL, reduced.DEMAND
        synchronized_model = (refinement.synchronized_howard() if capital_nodes == 40
                              else reduced.solve(full.SIGMA))
        aggregate_model = reduced.solve(full.SIGMA, aggregate_nodes=20)
    grid = full.Grid([k, k, k, demand])
    capitals, intercept = grid.coords[:3], grid.coords[3]
    # Price clearing is nodewise. Computing blocks avoids large temporary arrays.
    flow = np.empty(grid.shape)
    static_error = 0.
    for first in range(0, len(k), 4):
        block = slice(first, first+4)
        flow[block], error = full.cournot([stock[block] for stock in capitals], intercept[block])
        static_error = max(static_error, error)
    synchronized = synchronized_model["investment"]
    aggregate = aggregate_model["investment"]
    own_only = [synchronized((stock, intercept)) for stock in capitals]
    with_rivals = [aggregate((stock, capitals[(i+1)%3]+capitals[(i+2)%3], intercept))
                   for i, stock in enumerate(capitals)]
    return {"discount": full.R, "volatility": full.SIGMA, "shape": grid.shape,
            "static_equation_residual": static_error,
            "synchronized_own_stock_extension": audit_profile(grid, flow, own_only, static_error),
            "aggregate_extension": audit_profile(grid, flow, with_rivals, static_error)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON results to this file")
    parser.add_argument("--capital-nodes", type=int, choices=(20, 40), default=20,
                        help="number of nodes per firm's capital, with 20 demand and 20 aggregate nodes")
    args = parser.parse_args()
    destination = args.output
    result = json.dumps(run(args.capital_nodes), indent=2)
    if destination:
        destination.write_text(result+"\n", encoding="utf-8")
    else:
        print(result)
