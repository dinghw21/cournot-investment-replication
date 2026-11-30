"""Reproduce the matched-grid tables and full-state best-response check.

From this directory run python compare_cournot_models.py --output matched_model_results.json
Dependencies: Python, NumPy, SciPy, and the adjacent verify_projected_policy.py.
"""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

import verify_projected_policy as check


CAPITAL = np.linspace(.1, 10, 20)
DEMAND = np.linspace(.1, 15, 20)
TABLE_STATES = [(k, p) for k in (1., 5., 9.) for p in (5., 10., 14.)]


def rate_matrix(up, down, axis):
    """Construct minus the jump generator along one axis in C array order."""
    up, down = up.copy(), down.copy()
    top = [slice(None)]*up.ndim
    bottom = top.copy()
    top[axis], bottom[axis] = -1, 0
    up[tuple(top)] = 0
    down[tuple(bottom)] = 0
    stride = int(np.prod(up.shape[axis+1:], dtype=int))
    a, b = up.ravel(), down.ravel()
    return diags([a+b, -a[:-stride], -b[stride:]], [0, stride, -stride], format="csr")


def drift_matrix(v, spacing, axis):
    return rate_matrix(np.maximum(v, 0)/spacing, np.maximum(-v, 0)/spacing, axis)


def solve(sigma, aggregate_nodes=None, demand_grid=DEMAND):
    aggregate = np.linspace(.1, 20, aggregate_nodes) if aggregate_nodes else None
    axes = [CAPITAL, aggregate, demand_grid] if aggregate_nodes else [CAPITAL, demand_grid]
    grid = check.Grid(axes)
    own, p = grid.coords[0], grid.coords[-1]
    rival_stock = grid.coords[1]/2 if aggregate_nodes else own
    flow, static_error = check.cournot([own, rival_stock, rival_stock], p)
    dk, dp = CAPITAL[1]-CAPITAL[0], demand_grid[1]-demand_grid[0]
    demand_drift = check.KAPPA*(check.P_BAR-p)
    diffusion = 0.5*(sigma*p/dp)**2
    diffusion[..., [0, -1]] = 0
    exogenous = rate_matrix(np.maximum(demand_drift, 0)/dp+diffusion,
                            np.maximum(-demand_drift, 0)/dp+diffusion, p.ndim-1)
    exogenous.setdiag(exogenous.diagonal()+check.R)
    if aggregate_nodes:
        total_rival_stock = grid.coords[1]
        rival_point = (np.clip(rival_stock, CAPITAL[0], CAPITAL[-1]),
                       np.clip(own+rival_stock, aggregate[0], aggregate[-1]), p)
    value = flow/check.R
    action = check.optimal_action(value, own, dk)
    for iteration in range(1, 301):
        other_matrix = exogenous
        if aggregate_nodes:
            rule = RegularGridInterpolator(axes, action)
            rival_drift = 2*rule(rival_point)-check.DELTA*total_rival_stock
            other_matrix = other_matrix+drift_matrix(rival_drift, aggregate[1]-aggregate[0], 1)
        profile_matrix = other_matrix+drift_matrix(action-check.DELTA*own, dk, 0)
        payoff = flow-check.cost(action)
        try:
            value = check.evaluate(profile_matrix, payoff, value)
        except ArithmeticError:
            # The wider price box can make the iterative residual test bind.
            value = spsolve(profile_matrix.tocsc(), payoff.ravel()).reshape(grid.shape)
        equation_error = float(np.max(np.abs(profile_matrix@value.ravel()-payoff.ravel())))
        greedy = check.optimal_action(value, own, dk)
        best_matrix = other_matrix+drift_matrix(greedy-check.DELTA*own, dk, 0)
        best_error = float(np.max(np.abs(best_matrix@value.ravel()-(flow-check.cost(greedy)).ravel())))
        if (equation_error+best_error)/check.R < 1e-7 and np.max(np.abs(greedy-action)) < 1e-5:
            return {"axes": axes, "value": RegularGridInterpolator(axes, value),
                    "investment": RegularGridInterpolator(axes, action),
                    "diagnostics": {"sigma": sigma, "shape": grid.shape, "iterations": iteration,
                                    "static_residual": static_error, "policy_residual": equation_error,
                                    "best_response_residual": best_error,
                                    "max_policy_update": float(np.max(np.abs(greedy-action)))}}
        action = .5*(action+greedy)
    raise ArithmeticError("Reduced model did not reach its residual and policy tolerances")


def query(model, k, p):
    location = (k, 2*k, p) if len(model["axes"]) == 3 else (k, p)
    return {name: float(model[name](location)) for name in ("value", "investment")}


def derivatives(projection, k, p):
    """Exact derivatives of the multilinear interpolant inside the query cell."""
    ka, ra, _ = projection["axes"]
    i, j = np.searchsorted(ka, k)-1, np.searchsorted(ra, 2*k)-1
    k0, k1, r0, r1 = ka[i], ka[i+1], ra[j], ra[j+1]
    v = projection["value"]
    own = float((v((k1, 2*k, p))-v((k0, 2*k, p)))/(k1-k0))
    rival = float((v((k, r1, p))-v((k, r0, p)))/(r1-r0))
    cross = float((v((k1, r1, p))-v((k1, r0, p))-v((k0, r1, p))+v((k0, r0, p)))/
                  ((k1-k0)*(r1-r0)))
    return {"own": own, "aggregate_rivals": rival, "diagonal": own+2*rival, "own_rivals_cross": cross}


def changes(first, second):
    return {name: second[name]-first[name] for name in ("value", "investment")}


def sign_counts(values):
    tol = 1e-8
    values = np.asarray(values)
    return {"min": float(np.min(values)), "max": float(np.max(values)),
            "positive": int(np.sum(values > tol)), "negative": int(np.sum(values < -tol)),
            "within_1e-8_of_zero": int(np.sum(np.abs(values) <= tol))}


def run():
    fitted, timing = {}, {}
    for name, sigma, num in [("synchronized", .2, None), ("aggregate", .2, 20),
                             ("aggregate_refined", .2, 40), ("synchronized_035", .35, None),
                             ("aggregate_035", .35, 20), ("aggregate_2_bounded", 2., 20)]:
        start = perf_counter()
        fitted[name] = solve(sigma, num)
        timing[name] = round(perf_counter()-start, 2)
        print(name, timing[name], fitted[name]["diagnostics"], file=sys.stderr, flush=True)
    rows = []
    for k, p in TABLE_STATES:
        row = {"capital": k, "demand": p}
        row.update({name: query(model, k, p) for name, model in fitted.items()
                    if name != "aggregate_2_bounded"})
        row["aggregate_minus_synchronized"] = changes(row["synchronized"], row["aggregate"])
        row["refined_minus_synchronized"] = changes(row["synchronized"], row["aggregate_refined"])
        row["volatility_change_aggregate"] = changes(row["aggregate"], row["aggregate_035"])
        row["volatility_change_synchronized"] = changes(row["synchronized"], row["synchronized_035"])
        row["aggregate_value_derivatives"] = derivatives(fitted["aggregate"], k, p)
        rows.append(row)
    print("Table rows (k, x, 2D i, 3D i, refined i, 2D V, 3D V, refined V, high 3D V):",
          file=sys.stderr)
    for row in rows:
        print(row["capital"], row["demand"],
              [round(row[name]["investment"], 6) for name in ("synchronized", "aggregate", "aggregate_refined")],
              [round(row[name]["value"], 6) for name in ("synchronized", "aggregate", "aggregate_refined", "aggregate_035")],
              file=sys.stderr, flush=True)
    # Also count signs at all 18x18 interior (k,p) diagonal grid nodes.
    mesh_results = {}
    for key, first, second in [
            ("gap", "synchronized", "aggregate"), ("refined_gap", "synchronized", "aggregate_refined"),
            ("volatility_aggregate", "aggregate", "aggregate_035"),
            ("volatility_synchronized", "synchronized", "synchronized_035")]:
        diffs = [changes(query(fitted[first], k, p), query(fitted[second], k, p))
                 for k in CAPITAL[1:-1] for p in DEMAND[1:-1]]
        mesh_results[key] = {name: sign_counts([d[name] for d in diffs]) for name in diffs[0]}
    start = perf_counter()
    with TemporaryDirectory() as directory:
        archive = Path(directory)/"verified.npz"
        full = check.audit(fitted["aggregate"]["investment"], 20, save_profile=archive)
        with np.load(archive) as data:
            axes = [data["capital"]]*3+[data["demand"]]
            full_fields = {name: RegularGridInterpolator(axes, data[name]) for name in ("value", "investment")}
            for row in rows:
                k, p = row["capital"], row["demand"]
                row["full_corrected"] = {name: float(func((k, k, k, p))) for name, func in full_fields.items()}
    timing["full_grid_audit_and_correction"] = round(perf_counter()-start, 2)
    plot_capital = np.linspace(.7, 9.4, 31)
    plot_investment = [
        [float(k), query(fitted["synchronized"], k, 10.)["investment"],
         query(fitted["aggregate"], k, 10.)["investment"]] for k in plot_capital]
    rival_capital = np.linspace(.1, 1., 25)
    own_stock = np.ones_like(rival_capital)
    profits, _ = check.cournot([own_stock, rival_capital, 2.-rival_capital], 10.*own_stock)
    plot_operating_profit = np.column_stack((rival_capital, profits)).tolist()
    # Add 19 demand intervals, preserving all original price nodes and their spacing.
    wider_demand = np.linspace(DEMAND[0], 2*DEMAND[-1]-DEMAND[0], 39)
    wider_box = {}
    for sigma in (.2, .35):
        sync_wide = solve(sigma, demand_grid=wider_demand)
        agg_wide = solve(sigma, 20, demand_grid=wider_demand)
        wider_box[str(sigma)] = {"synchronized": query(sync_wide, 5., 10.),
                                 "aggregate": query(agg_wide, 5., 10.),
                                 "synchronized_diagnostics": sync_wide["diagnostics"],
                                 "aggregate_diagnostics": agg_wide["diagnostics"]}
    return {"parameters": {"r": check.R, "delta": check.DELTA, "phi": check.PHI, "n": 3,
                           "kappa": check.KAPPA, "mean_demand": check.P_BAR, "gamma": check.GAMMA,
                           "alpha": check.ALPHA, "A": check.TFP, "wage": check.WAGE},
            "axes_endpoints": {"own_capital": [.1, 10], "rival_sum": [.1, 20], "demand": [.1, 15]},
            "rows": rows, "sign_counts_interior_diagonal_grid": mesh_results,
            "figure": {"investment_k_synchronized_aggregate": plot_investment,
                       "profit_rival_stock_and_own_profit": plot_operating_profit},
            "high_volatility_finite_box_only_k5_p10": query(fitted["aggregate_2_bounded"], 5., 10.),
            "demand_upper_29_9_k5_p10": wider_box,
            "solver_diagnostics": {name: model["diagnostics"] for name, model in fitted.items()},
            "full_game_test_of_new_aggregate_rule": full, "seconds_this_run": timing}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write JSON to this file instead of stdout")
    destination = parser.parse_args().output
    content = json.dumps(run(), indent=2)
    if destination:
        destination.write_text(content+"\n", encoding="utf-8")
    else:
        print(content)
