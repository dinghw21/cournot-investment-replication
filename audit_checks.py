"""Reproduce the additional experiments in the Cournot paper audit.

Run with Python, NumPy and SciPy: python audit_checks.py
The default locates the supplied Code folder relative to this file. A different
copy can be selected with --code-dir. Results are written to standard output.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def endpoint_occupancy(demand, sigma, model):
    """Discounted fraction of time at the demand cap, starting at x=10."""
    spacing = demand[1] - demand[0]
    drift = model.KAPPA * (model.P_BAR - demand)
    diffusion = 0.5 * (sigma * demand / spacing) ** 2
    diffusion[[0, -1]] = 0
    up = np.maximum(drift, 0) / spacing + diffusion
    down = np.maximum(-drift, 0) / spacing + diffusion
    up[-1] = down[0] = 0
    operator = np.diag(model.R + up + down) - np.diag(up[:-1], 1) - np.diag(down[1:], -1)
    target = np.zeros(len(demand))
    target[-1] = model.R
    return float(np.interp(10.0, demand, np.linalg.solve(operator, target)))


def static_example(stocks, model):
    """Independent nested scalar roots for the example in Figure 1."""
    m = 1 / (1 - model.GAMMA)
    beta = m - 1
    c = model.WAGE / model.TFP ** m

    def output(price, stock):
        if price == 0:
            return 0.0
        return brentq(lambda q: model.ALPHA * q + m * c * (q / stock) ** beta - price,
                      0, price / model.ALPHA)

    def excess(price):
        return price + model.ALPHA * sum(output(price, s) for s in stocks) - 10.0

    price = brentq(excess, 0.0, 10.0)
    q = output(price, stocks[0])
    return price * q - c * q ** m / stocks[0] ** beta


def run(code_dir, experiment):
    sys.path.insert(0, str(code_dir.resolve()))
    import compare_cournot_models as reduced
    import verify_projected_policy as full

    k = reduced.CAPITAL
    demand = reduced.DEMAND
    if experiment == "wide":
        demand = np.linspace(0.1, 29.9, 39)
    elif experiment == "demand-mesh":
        demand = np.linspace(0.1, 15.0, 39)
    shared = [int(np.argmin(np.abs(demand - x))) for x in reduced.DEMAND]
    if not np.allclose(demand[shared], reduced.DEMAND, rtol=0, atol=1e-12):
        raise ValueError("The comparison requires every original demand node")
    aggregate = reduced.solve(full.SIGMA, 20, demand_grid=demand)["investment"]
    synchronized = reduced.solve(full.SIGMA, demand_grid=demand)["investment"]
    grid = full.Grid([k, k, k, demand])
    stocks = grid.coords[:3]
    x = grid.coords[-1]
    flow = np.empty(grid.shape)
    static_residual = 0.0
    for start in range(0, len(k), 4):
        block = slice(start, start + 4)
        flow[block], error = full.cournot([s[block] for s in stocks], x[block])
        static_residual = max(static_residual, error)
    flow_error = full.flow_error_bound(stocks, x, static_residual)
    rules = {
        "aggregate": [
            aggregate((s, stocks[(i + 1) % 3] + stocks[(i + 2) % 3], x))
            for i, s in enumerate(stocks)
        ],
        "synchronized": [synchronized((s, x)) for s in stocks],
    }
    if experiment == "baseline":
        rules["own_only"] = [aggregate((s, 2 * s, x)) for s in stocks]

    def check_rivals(rival_rule, focal_rules):
        rival_drifts = [
            rules[rival_rule][i] - full.DELTA * stocks[i] for i in (1, 2)
        ]
        other = grid.discounted_generator([np.zeros(grid.shape), *rival_drifts])

        def matrix(action):
            return other + reduced.drift_matrix(action - full.DELTA * stocks[0], k[1] - k[0], 0)

        def evaluate(action, initial):
            operator = matrix(action)
            income = flow - full.cost(action)
            value = full.evaluate(operator, income, initial)
            residual = np.max(np.abs(operator @ value.ravel() - income.ravel()))
            return value, residual

        start_value, _ = evaluate(rules[rival_rule][0], flow / full.R)
        best_value = start_value
        for _ in range(60):
            action = full.optimal_action(best_value, stocks[0], k[1] - k[0])
            best_value, _ = evaluate(action, best_value)
            greedy = full.optimal_action(best_value, stocks[0], k[1] - k[0])
            residual = matrix(greedy) @ best_value.ravel() - (flow - full.cost(greedy)).ravel()
            best_error = np.max(np.abs(residual))
            if best_error < 1e-8:
                break
        else:
            raise RuntimeError("Best response did not meet residual tolerance")

        records = {}
        reference_value = None
        for name in focal_rules:
            value, policy_error = evaluate(rules[name][0], start_value)
            gain = best_value - value
            sample_k = int(np.argmin(abs(k - 1.0)))
            sample_x = shared[int(np.argmin(abs(reduced.DEMAND - 10.0)))]
            sample = (sample_k, sample_k, sample_k, sample_x)
            index = np.unravel_index(np.argmax(gain), grid.shape)
            bound = (best_error + policy_error + 2 * flow_error) / full.R
            if np.min(value - (policy_error + flow_error) / full.R) <= 0:
                raise ValueError("Nonpositive payoff denominator")
            records[name] = {
                "maximum_gain": float(gain[index]),
                "maximizing_state": [float(coord[index]) for coord in grid.coords],
                "maximum_percent_gain": float(100 * np.max(gain / value)),
                "maximum_gain_original_nodes": float(np.max(gain[..., shared])),
                "maximum_percent_original_nodes": float(
                    100 * np.max((gain / value)[..., shared])
                ),
                "common_interior_node_gain": float(gain[sample]),
                "uniform_absolute_gain_error": float(bound),
            }
            if reference_value is None:
                reference_value = value
            else:
                improvement = value - reference_value
                comparison = {
                    "first_focal_rule": focal_rules[0],
                    "minimum_payoff_improvement": float(improvement.min()),
                    "maximum_payoff_improvement": float(improvement.max()),
                    "common_interior_node_improvement": float(improvement[sample]),
                }
                available = best_value - reference_value
                if np.min(available) > bound:
                    recovered = improvement / available
                    comparison["minimum_fraction_of_available_gain_recovered"] = float(recovered.min())
                    comparison["common_interior_fraction_recovered"] = float(recovered[sample])
                records[name]["comparison_with_first_focal_rule"] = comparison
        return records

    if experiment != "baseline":
        results = {name: check_rivals(name, [name]) for name in rules}
    else:
        results = {
            "synchronized": check_rivals("synchronized", ["synchronized", "own_only"]),
            "aggregate": check_rivals("aggregate", ["synchronized", "own_only", "aggregate"]),
            "own_only": check_rivals("own_only", ["own_only"]),
            "static_example": {
                "equal": static_example((1, 1, 1), full),
                "unequal": static_example((1, 0.1, 1.9), full),
            },
        }
    results["discounted_demand_cap_occupancy"] = {
        str(sigma): endpoint_occupancy(demand, sigma, full) for sigma in (0.2, 0.35)
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-dir", type=Path, default=Path(__file__).resolve().parent
                        / "Cournot-investment-revised" / "Code")
    parser.add_argument("--experiment", choices=("baseline", "wide", "demand-mesh", "all"), default="all")
    args = parser.parse_args()
    selected = ("baseline", "wide", "demand-mesh") if args.experiment == "all" else (args.experiment,)
    print(json.dumps({experiment: run(args.code_dir, experiment) for experiment in selected}, indent=2))
