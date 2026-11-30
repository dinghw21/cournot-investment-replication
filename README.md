# A Continuous-Time Dynamic Cournot Game with Stochastic Demand and Capital Adjustment Costs

Haowei Ding

- [Version 3 (November 28, 2026)](paper-v3.pdf) · Adds the fixed-rival comparison in Table 4 and two demand-grid checks.
- [Version 2 (November 23, 2026)](paper-v2.pdf) · 13-page layout of the same manuscript as v1.
- [Version 1 (November 23, 2026)](paper-v1.pdf) · Original 10-page writing sample.

How much must a firm know about its rivals to invest well? I compare investment rules in a continuous-time Cournot industry by computing the gain from a unilateral deviation on the same three-firm grid. The scripts construct their inputs from the model parameters. No external data are needed.

## Results shared by all three versions

From the repository root, use Python 3.13 and install NumPy and SciPy with `python -m pip install -r requirements.txt`. A virtual environment is useful for keeping these dependencies separate.

```sh
mkdir reproduced
python Code/compare_cournot_models.py --output reproduced/matched_model_results.json
python Code/refine_capital.py --output reproduced/capital_refinement.json
python Code/audit_synchronized.py --output reproduced/synchronized_deviations.json
python Code/audit_synchronized.py --capital-nodes 40 --output reproduced/refined_deviations.json
python Code/verify_projected_policy.py
```

The saved [reference outputs](results/) correspond to those commands in order. The last script prints JSON to standard output. It can also save the corrected strategy and value arrays with `--save-profile reproduced/projected_profile.npz`.

| Script | Results in the paper |
| --- | --- |
| [`compare_cournot_models.py`](Code/compare_cournot_models.py) | Investment and value in Table 1, data for Figure 1, full-state policy correction and residuals, and the demand-domain expansion |
| [`refine_capital.py`](Code/refine_capital.py) | Capital-grid and capital-share sensitivity in Table 2 |
| [`audit_synchronized.py`](Code/audit_synchronized.py) | Unilateral deviation gains in Table 3 on the 160,000-state and 1.28-million-state grids |
| [`verify_projected_policy.py`](Code/verify_projected_policy.py) | Shared full-state routines and a standalone projected-policy check |

## Additional v3 experiments

With the rivals' synchronized policies fixed, the own-stock rule in Table 4 recovers at least 97.54% of the payoff gain available to a fully informed deviator at every baseline grid state. The other experiments widen the demand range or refine the demand grid.

From the repository root, run the command below. The `--code-dir Code` option points the script to the shared routines in this repository layout.

```sh
python audit_checks.py --code-dir Code --experiment all > reproduced/audit_checks.json
```

The [v3 reference output](results/audit_checks.json) includes `baseline` for Table 4 and the recovery calculation, `wide` for the wider demand range, and `demand-mesh` for the finer grid. Pass any of these names to `--experiment` to run it on its own. Run times and small floating-point differences can vary by machine.
