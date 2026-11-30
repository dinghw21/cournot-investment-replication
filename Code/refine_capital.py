"""Compare capital meshes and production shares using the matched reduced-model solver.

Run python refine_capital.py --output capital_refinement.json in this directory.
All comparisons use the same 18 by 18 interior states from the original grid.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import compare_cournot_models as matched


@contextmanager
def model_parameters(capital_nodes, gamma):
    """Set the two calibration constants read by the existing standalone solver."""
    original_capital = matched.CAPITAL
    original_gamma = matched.check.GAMMA
    try:
        matched.CAPITAL = np.linspace(original_capital[0], original_capital[-1], capital_nodes)
        matched.check.GAMMA = gamma
        yield
    finally:
        matched.CAPITAL = original_capital
        matched.check.GAMMA = original_gamma


def synchronized_howard():
    """At the fine grid's lower corner a damped policy cycles across the drift kink.

    Undamped Howard improvement replaces that action with an actual branch maximizer.
    The finite-chain objective, endpoint treatment, and stopping tests are unchanged.
    """
    check = matched.check
    axes = [matched.CAPITAL, matched.DEMAND]
    grid = check.Grid(axes)
    own, intercept = grid.coords
    spacing = axes[0][1] - axes[0][0]
    flow, static_error = check.cournot([own, own, own], intercept)
    value = flow / check.R
    action = check.optimal_action(value, own, spacing)
    for step in range(1, 101):
        matrix = grid.discounted_generator([action - check.DELTA*own])
        payoff = flow - check.cost(action)
        value = check.evaluate(matrix, payoff, value)
        policy_error = np.max(np.abs(matrix @ value.ravel() - payoff.ravel()))
        greedy = check.optimal_action(value, own, spacing)
        improved_matrix = grid.discounted_generator([greedy - check.DELTA*own])
        best_error = np.max(np.abs(improved_matrix @ value.ravel() - (flow - check.cost(greedy)).ravel()))
        policy_change = np.max(np.abs(greedy - action))
        if (policy_error + best_error)/check.R < 1e-7 and policy_change < 1e-5:
            diagnostics = {"sigma": check.SIGMA, "shape": grid.shape, "iterations": step,
                           "static_residual": static_error, "policy_residual": float(policy_error),
                           "best_response_residual": float(best_error), "max_policy_update": float(policy_change),
                           "policy_improvement": "undamped Howard"}
            return {"axes": axes, "value": RegularGridInterpolator(axes, value),
                    "investment": RegularGridInterpolator(axes, action), "diagnostics": diagnostics}
        action = greedy
    raise ArithmeticError("Undamped synchronized policy did not pass the residual and policy tests")


def solve_pair(capital_nodes, gamma, rival_nodes, capital, demand):
    with model_parameters(capital_nodes, gamma):
        synchronized = synchronized_howard() if capital_nodes == 40 else matched.solve(.2)
        aggregate = matched.solve(.2, aggregate_nodes=rival_nodes)

    own_points = (capital, demand)
    aggregate_points = (capital, 2 * capital, demand)
    investment_gap = aggregate["investment"](aggregate_points) - synchronized["investment"](own_points)
    value_gap = aggregate["value"](aggregate_points) - synchronized["value"](own_points)
    rows = []
    for k, x in matched.TABLE_STATES:
        d = matched.query(synchronized, k, x)
        a = matched.query(aggregate, k, x)
        rows.append({"k": k, "x": x, "synchronized": d, "aggregate": a,
                     "aggregate_minus_synchronized": matched.changes(d, a)})
    summary = {
        "capital_nodes": capital_nodes,
        "rival_capital_nodes": rival_nodes,
        "demand_nodes": len(matched.DEMAND),
        "gamma": gamma,
        "investment_gap": matched.sign_counts(investment_gap),
        "value_gap": matched.sign_counts(value_gap),
        "rows": rows,
        "solver_residuals_and_shapes": {"synchronized": synchronized["diagnostics"],
                                      "aggregate": aggregate["diagnostics"]},
    }
    return summary, investment_gap


def run():
    # Each point is the same economic initial state in all four model comparisons.
    capital, demand = np.meshgrid(matched.CAPITAL[1:-1], matched.DEMAND[1:-1], indexing="ij")
    summaries = {}
    gaps = {}
    for name, own_nodes, rival_nodes, gamma in [
        ("baseline", 20, 20, .30), ("rival_stock_refinement", 20, 40, .30),
        ("own_stock_refinement", 40, 20, .30), ("interior_share", 20, 20, .35)
    ]:
        summaries[name], gaps[name] = solve_pair(own_nodes, gamma, rival_nodes, capital, demand)

    for name in ("rival_stock_refinement", "own_stock_refinement", "interior_share"):
        change = gaps[name] - gaps["baseline"]
        worst = np.unravel_index(np.argmax(np.abs(change)), change.shape)
        summaries[name]["investment_gap_change_from_baseline"] = {
            "max_absolute_change": float(np.abs(change[worst])),
            "state_k_x_at_max_absolute_change": [float(capital[worst]), float(demand[worst])],
            "positive_to_tie": int(np.count_nonzero((gaps["baseline"] > 1e-8) & (np.abs(gaps[name]) <= 1e-8))),
            "tie_to_positive": int(np.count_nonzero((np.abs(gaps["baseline"]) <= 1e-8) & (gaps[name] > 1e-8))),
        }
    return {"sigma": .20, "sign_tolerance": 1e-8, "comparison_states": int(capital.size),
            "common_diagonal_capitals": matched.CAPITAL[1:-1].tolist(),
            "common_demand_intercepts": matched.DEMAND[1:-1].tolist(), "experiments": summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write JSON to a file instead of stdout")
    destination = parser.parse_args().output
    report = json.dumps(run(), indent=2, allow_nan=False)
    if destination:
        destination.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
