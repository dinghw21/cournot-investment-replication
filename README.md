# A Continuous-Time Dynamic Cournot Game with Stochastic Demand and Capital Adjustment Costs

Haowei Ding · November 23, 2026

[Read the paper (PDF)](paper.pdf)

How much must a firm know about its rivals to invest well? I compare two investment rules in a continuous-time Cournot industry by computing the gain from a unilateral deviation on the same three-firm grid. This repository contains the paper, the Python code for the numerical experiments, and the reference results. The scripts construct their inputs from the model parameters. No external data are needed.

## Reproduce the results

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
| [`compare_cournot_models.py`](Code/compare_cournot_models.py) | Investment and value in Table 1, the numerical data for Figure 1, and the wider demand-grid check |
| [`refine_capital.py`](Code/refine_capital.py) | Capital-grid and capital-share sensitivity in Table 2 |
| [`audit_synchronized.py`](Code/audit_synchronized.py) | Unilateral deviation gains in Table 3 on the 160,000-state and 1.28-million-state grids |
| [`verify_projected_policy.py`](Code/verify_projected_policy.py) | Full-state policy correction and numerical residuals in Appendix C |

On the baseline grid, the maximum unilateral deviation gain is approximately 16.704 under the synchronized own-stock rule and 0.01303 under the aggregate rule. Run times and small floating-point differences can vary by machine.
