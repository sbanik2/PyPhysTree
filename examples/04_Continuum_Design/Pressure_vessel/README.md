# Pressure vessel design

Minimizes the total cost (material, forming and welding) of a cylindrical pressure vessel. The four design variables are `[T_s, T_h, R, L]` (shell thickness, head thickness, inner radius, length of the cylindrical section).

## Problem formulation

- Objective: `f(x) = 0.6224 T_s R L + 1.7781 T_h R² + 3.1661 T_s² L + 19.84 T_s² R`
- Four constraints `g(x) ≤ 0`: `−T_s + 0.0193 R`, `−T_h + 0.00954 R`, `−π R² L − (4/3) π R³ + 1,296,000`, `L − 240`
- Bounds: `0 ≤ T_s, T_h ≤ 99`, `10 ≤ R, L ≤ 200`
- The thicknesses `T_s` and `T_h` are continuous variables.
- Infeasible designs receive a penalty of 10¹⁰.

The best-known optimum of this continuous formulation is 5885.3328.

## Settings

| Setting | Value |
| :--- | :--- |
| Sampler | logistic (MCTS-L), paper logistic settings (`global_mix = 0.5`, `global_model = "repo"`, `n_rbf = 50`) |
| Trees / top-k | 20 / 5 |
| α / δ (drop factor) / C_min | 0.1 / 0.9 / 0.1 |
| a range / b₀ | [0.008, 0.08] / 0.5 |
| Target | 5000 |
| Evaluation budget per run | 15,000 |
| Independent runs | 30 |

These are the same fixed tree settings used for the fixed-setting benchmark comparison.

## Run

```bash
python -u Design_optimize.py --trials 30 --workers 30 --seed-base 2026
```

Trial *i* uses seed `2026 + i − 1`, so the 30 runs use seeds 2026–2055. Runs are deterministic for a given seed. Set `--workers` to the number of available cores. Run the script as a `.py` file, not from a Jupyter cell.

## Results

| | Value |
| :--- | :--- |
| Best cost | **5888.414743776** (trial 6, seed 2031) |
| Best design `[T_s, T_h, R, L]` | [0.77996061, 0.38553493, 40.41246688, 198.71206046] |
| Gap to best-known optimum | 0.052% |

To reproduce the best run only:

```bash
python -u Design_optimize.py --trials 1 --workers 1 --seed-base 2031
```

## Output

`trial_results.json` records, for every trial, the seed, best cost, best design, constraint values, feasibility and the complete ordered list of objective evaluations. `best_overall` holds the lowest-cost feasible trial. The script will not overwrite an existing `trial_results.json`. The full results file is archived on Zenodo (see the main README).

## Analysis

Run `Analyze.ipynb` in the directory containing `trial_results.json`. It produces the convergence plot, the cost comparison with literature results and the PCA plot of optimized designs. The notebook requires `adjustText`; `Helvetica.ttf` beside the notebook is used for the figure font if present.
