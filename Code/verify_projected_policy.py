"""Check the Appendix 3D rule in the full three-firm finite-state game.

Run with Python, NumPy and SciPy: python verify_projected_policy.py
Pass --save-profile result.npz to save the corrected 20^4 strategy and value.
Parameters, outward jump suppression and demand endpoints match the 3D MATLAB
listing. Robust root solves replace its static failure fallback. Units of the
reported gain are discounted profits of one firm at a given initial state.
"""
import argparse
import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, bicgstab


R, DELTA, PHI = 0.05, 0.1, 2.0
KAPPA, P_BAR, SIGMA = 0.1, 10.0, 0.2
GAMMA, ALPHA, WAGE, TFP = 0.3, 1.0, 1.0, 1.0


def cournot(capitals, intercept):
    """Invert marginal cost plus alpha*q at a quoted market price."""
    exponent = GAMMA / (1 - GAMMA)
    powers = 1 / exponent
    coefficients = [WAGE / ((1 - GAMMA) * (TFP * k**GAMMA)**(1 / (1 - GAMMA)))
                    for k in capitals]

    def quantities(price):
        outputs = []
        for b in coefficients:
            # Write marginal cost as price*z. Then z+c*z**powers=1.
            c = ALPHA * price**(powers - 1) / b**powers
            z = np.minimum(1.0, c**(-1 / powers))
            for _ in range(9):
                term = c * z**(powers - 1)
                z -= (z * (1 + term) - 1) / (1 + powers * term)
            outputs.append((price * z / b)**powers)
        return outputs

    lo, hi = np.zeros_like(intercept), intercept.copy()
    for _ in range(46):
        price = (lo + hi) / 2
        excess = price + ALPHA * sum(quantities(price)) - intercept
        lo, hi = np.where(excess < 0, price, lo), np.where(excess < 0, hi, price)
    price = (lo + hi) / 2
    outputs = quantities(price)
    if any(np.max(q) > np.max(intercept)/ALPHA for q in outputs):
        raise ArithmeticError("Quantity outside support of the static error bound")
    error = np.max(np.abs(price + ALPHA * sum(outputs) - intercept))
    for q, b in zip(outputs, coefficients):
        error = max(error, np.max(np.abs(price - ALPHA * q - b*q**exponent)))
    labor = (outputs[0] / (TFP * capitals[0]**GAMMA))**(1 / (1 - GAMMA))
    return price * outputs[0] - WAGE * labor, float(error)


class Grid:
    def __init__(self, axes):
        self.axes = axes
        self.coords = np.meshgrid(*axes, indexing="ij")
        self.shape = self.coords[0].shape
        self.size = self.coords[0].size
        self.indices = np.arange(self.size).reshape(self.shape)

    def discounted_generator(self, capital_drifts, discount=R):
        """Return discount*I-Q with row sums equal to discount."""
        rows, columns, entries = [], [], []
        diagonal = np.full(self.shape, discount)
        p = self.coords[-1]
        drifts = [*capital_drifts, KAPPA * (P_BAR - p)]
        for axis, (levels, drift) in enumerate(zip(self.axes, drifts)):
            spacing = levels[1] - levels[0]
            rate_up = np.maximum(drift, 0) / spacing
            rate_down = np.maximum(-drift, 0) / spacing
            if axis == len(self.axes) - 1:
                diffusion = 0.5 * (SIGMA * p / spacing)**2
                diffusion[..., [0, -1]] = 0
                rate_up, rate_down = rate_up + diffusion, rate_down + diffusion
            left = [slice(None)] * len(self.axes)
            right = left.copy()
            left[axis], right[axis] = slice(0, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            for origin, target, rate in [(left, right, rate_up), (right, left, rate_down)]:
                diagonal[origin] += rate[origin]
                rows.append(self.indices[origin].ravel())
                columns.append(self.indices[target].ravel())
                entries.append(-rate[origin].ravel())
        rows.append(self.indices.ravel())
        columns.append(self.indices.ravel())
        entries.append(diagonal.ravel())
        mat = coo_matrix((np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))),
                         shape=(self.size, self.size)).tocsr()
        mat.eliminate_zeros()
        return mat


def evaluate(mat, flow, initial):
    inverse_diag = 1 / mat.diagonal()
    jacobi = LinearOperator(mat.shape, matvec=lambda x: inverse_diag * x)
    value, info = bicgstab(mat, flow.ravel(), x0=initial.ravel(), rtol=2e-13,
                          atol=0, maxiter=5000, M=jacobi)
    if info or np.max(np.abs(mat @ value - flow.ravel())) > 1e-8:
        raise ArithmeticError(f"Unresolved policy linear system (solver status {info})")
    return value.reshape(flow.shape)


def slopes(value, spacing, extrapolate):
    diffs = np.diff(value, axis=0) / spacing
    fwd_edge = diffs[-1:] if extrapolate else np.zeros_like(diffs[-1:])
    back_edge = diffs[:1] if extrapolate else np.zeros_like(diffs[:1])
    return np.concatenate([diffs, fwd_edge]), np.concatenate([back_edge, diffs])


def cost(action):
    return action + PHI * action**2


def flow_error_bound(capitals, intercept, static_error):
    # Compare the clearing-price root and inverse supplies to their exact values.
    n = len(capitals)
    q_max = float(np.max(intercept))/ALPHA
    k_min = min(float(np.min(k)) for k in capitals)
    exponent = GAMMA/(1-GAMMA)
    mc_max = WAGE*q_max**exponent/((1-GAMMA)*(TFP*k_min**GAMMA)**(1/(1-GAMMA)))
    profit_lipschitz = 2*ALPHA*q_max + GAMMA*(1+exponent)*mc_max
    # The clearing map has slope >=1. Each inverse supply is 1/alpha-Lipschitz.
    quantity_error = (n+2)*static_error/ALPHA
    return q_max*static_error + profit_lipschitz*quantity_error


def appendix_policy():
    k, aggregate, p = np.linspace(.1, 10, 20), np.linspace(.1, 20, 20), np.linspace(.1, 15, 20)
    grid = Grid([k, aggregate, p])
    own, rivals, intercept = grid.coords
    flow, static_error = cournot([own, rivals/2, rivals/2], intercept)
    rival_coords = (np.clip(rivals/2, k[0], k[-1]),
                    np.clip(own + rivals/2, aggregate[0], aggregate[-1]), intercept)
    value = flow / R
    rival_policy = np.zeros_like(value)
    for step in range(1, 501):
        fwd, back = slopes(value, k[1] - k[0], extrapolate=True)
        a_up, a_down = np.maximum(0, (fwd-1)/(2*PHI)), np.maximum(0, (back-1)/(2*PHI))
        action = np.where(a_up > DELTA*own, a_up,
                          np.where(a_down < DELTA*own, a_down, DELTA*own))
        interp = RegularGridInterpolator(grid.axes, action)
        target = interp(rival_coords)
        rival_policy = target if step == 1 else .9*rival_policy + .1*target
        mat = grid.discounted_generator([action-DELTA*own, 2*rival_policy-DELTA*rivals],
                                        discount=1+R)
        new_value = evaluate(mat, flow-cost(action)+value, value)
        change = np.max(np.abs(new_value-value))
        value = new_value
        if change < 1e-5:
            return interp, {"iterations": step, "value_change": float(change),
                            "static_residual": static_error,
                            "rival_policy_change_from_target": float(np.max(np.abs(rival_policy-target)))}
    raise ArithmeticError("3D appendix rule did not converge")


def optimal_action(value, k, spacing):
    # With outward jumps suppressed, the outward continuation slope is zero.
    fwd, back = slopes(value, spacing, extrapolate=False)
    threshold = DELTA*k
    high = np.maximum(threshold, (fwd-1)/(2*PHI))
    low = np.clip((back-1)/(2*PHI), 0, threshold)
    high_payoff = -cost(high) + (high-threshold)*fwd
    low_payoff = -cost(low) + (low-threshold)*back
    return np.where(high_payoff > low_payoff, high, low)


def audit(rule, capital_nodes, demand_nodes=20, save_profile=None):
    k, p = np.linspace(.1, 10, capital_nodes), np.linspace(.1, 15, demand_nodes)
    grid = Grid([k, k, k, p])
    k1, k2, k3, intercept = grid.coords
    flow, static_error = cournot([k1, k2, k3], intercept)
    capital = [k1, k2, k3]
    static_gain_error = 2*flow_error_bound(capital, intercept, static_error)/R
    actions = [rule((capital[i], capital[(i+1)%3]+capital[(i+2)%3], intercept))
               for i in range(3)]
    fixed_drifts = [a - DELTA*stock for a, stock in zip(actions[1:], capital[1:])]

    def matrix(a):
        return grid.discounted_generator([a-DELTA*k1, *fixed_drifts])

    def equation_error(a, v):
        return float(np.max(np.abs((matrix(a) @ v.ravel()).reshape(grid.shape) -
                                   (flow-cost(a)))))

    profile = evaluate(matrix(actions[0]), flow-cost(actions[0]), flow/R)
    profile_error = equation_error(actions[0], profile)
    value = profile
    best = optimal_action(value, k1, k[1]-k[0])
    for step in range(1, 61):
        value = evaluate(matrix(best), flow-cost(best), value)
        best = optimal_action(value, k1, k[1]-k[0])
        bellman_error = equation_error(best, value)
        if bellman_error < 1e-8:
            break
    else:
        raise ArithmeticError("Full-state policy improvement did not converge")
    gain = value-profile
    idx = np.unravel_index(np.argmax(gain), grid.shape)
    row = np.arange(len(k))
    diagonal_gain = gain[row, row, row, :]
    middle = gain[1:-1, 1:-1, 1:-1, 1:-1]
    midarg = tuple(i+1 for i in np.unravel_index(np.argmax(middle), middle.shape))
    err = (profile_error+bellman_error)/R
    results = {"capital_nodes_each": len(k), "demand_nodes": len(p), "states": grid.size,
            "static_equation_residual": static_error, "policy_improvement_steps": step,
            "profile_evaluation_residual": profile_error, "best_response_residual": bellman_error,
            "gain_error_bound_given_computed_static_profits": err,
            "gain_error_bound_including_static_roots": err+static_gain_error,
            "min_gain": float(np.min(gain)), "max_gain": float(gain[idx]),
            "max_gain_state": [float(x[idx]) for x in grid.coords],
            "profile_value_at_max": float(profile[idx]), "best_value_at_max": float(value[idx]),
            "max_gain_interior_nodes": float(gain[midarg]),
            "max_gain_interior_state": [float(x[midarg]) for x in grid.coords],
            "max_gain_equal_capitals": float(np.max(diagonal_gain))}
    if capital_nodes == 20:
        corrected = correct_full_profile(grid, flow, actions[0], profile, save_profile)
        corrected["uniform_gain_upper_bound_including_static_roots"] = (
            corrected["uniform_gain_upper_bound_given_computed_static_profits"]+static_gain_error)
        results["corrected_profile"] = corrected
    return results


def correct_full_profile(grid, flow, action, value, save_profile):
    """Damp simultaneous policy improvements; certify the returned profile independently."""
    # Make the focal policy explicitly invariant to permutation of its two rivals.
    def rival_symmetric(table):
        return 0.5*(table+table.swapaxes(1, 2))

    k1, k2, k3, _ = grid.coords
    flow = rival_symmetric(flow)
    action = rival_symmetric(action)
    spacing = grid.axes[0][1]-grid.axes[0][0]
    for step in range(1, 151):
        # Any player uses the focal table with its own capital in the first slot.
        rival_drifts = [action.swapaxes(0, 1)-DELTA*k2, action.swapaxes(0, 2)-DELTA*k3]

        def matrix(own):
            return grid.discounted_generator([own-DELTA*k1, *rival_drifts])

        def residual(mat, table, own):
            return float(np.max(np.abs((mat @ table.ravel()).reshape(flow.shape)-(flow-cost(own)))))

        profile_matrix = matrix(action)
        value = evaluate(profile_matrix, flow-cost(action), value)
        # Use the exact pointwise maximizer for certification, prior to symmetrization.
        exact_greedy = optimal_action(value, k1, spacing)
        greedy = rival_symmetric(exact_greedy)
        best_residual = residual(matrix(exact_greedy), value, exact_greedy)
        own_residual = residual(profile_matrix, value, action)
        gain_bound = (own_residual+best_residual)/R
        if gain_bound < 1e-7:
            if save_profile:
                np.savez_compressed(save_profile, capital=grid.axes[0], demand=grid.axes[-1],
                                    investment=action, value=value,
                                    axis_order=["own_capital", "rival_1_capital",
                                                "rival_2_capital", "demand"])
            return {"damped_improvement_iterations": step, "policy_evaluation_residual": own_residual,
                    "optimality_residual": best_residual,
                    "uniform_gain_upper_bound_given_computed_static_profits": gain_bound}
        action = 0.5*(action+greedy)
    raise ArithmeticError("Full-state symmetric correction did not reach its gain target")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-profile", metavar="FILE.npz",
                        help="save the focal firm's corrected full-grid investment and value arrays")
    args = parser.parse_args()
    rule, info = appendix_policy()
    results = {"sigma": SIGMA, "discount": R, "appendix_3d": info,
               "full_games": [audit(rule, size, save_profile=args.save_profile) for size in (10, 20)]}
    print(json.dumps(results, indent=2))
