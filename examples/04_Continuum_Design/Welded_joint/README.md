# Welded beam design

Minimizes the fabrication cost of a welded beam subject to shear stress, bending stress, end deflection, buckling load and geometric constraints. The four design variables are `[h, l, t, b]` (weld thickness, weld length, bar height, bar thickness).

## Problem formulation

- Objective: `f(x) = 1.10471 h² l + 0.04811 t b (14 + l)`
- Seven constraints `g(x) ≤ 0`: shear stress τ ≤ 13,600 psi, bending stress σ ≤ 30,000 psi, end deflection δ ≤ 0.25 in, `h ≤ b`, buckling load `P ≤ P_c`, `h ≥ 0.125`, and `1.10471 h² l + 0.04811 t b (14 + l) ≤ 5`
- Polar moment of inertia: `J = 2√2 h l [l²/12 + ((h + t)/2)²]`; deflection: `δ = 6PL³ / (E b t³)`
- Constants: P = 6,000 lb, L = 14 in, E = 30×10⁶ psi, G = 12×10⁶ psi
- Bounds: `0.1 ≤ h, b ≤ 2.0`, `0.1 ≤ l, t ≤ 10.0`
- Infeasible designs receive a penalty of 10¹⁰.

The best-known optimum of this formulation is 1.724852.

## Settings

| Setting | Value |
| :--- | :--- |
| Sampler | logistic (MCTS-L), paper logistic settings (`global_mix = 0.5`, `global_model = "repo"`, `n_rbf = 50`) |
| Trees / top-k | 20 / 5 |
| α / δ (drop factor) / C_min | 0.1 / 0.9 / 0.1 |
| a range / b₀ | [0.008, 0.08] / 0.5 |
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
| Best cost | **1.725124712** (trial 21, seed 2046) |
| Best design `[h, l, t, b]` | [0.20553055, 3.47476742, 9.03665306, 0.20572949] |
| Gap to best-known optimum | 0.016% |

To reproduce the best run only:

```bash
python -u Design_optimize.py --trials 1 --workers 1 --seed-base 2046
```

## Output

`trial_results.json` records, for every trial, the seed, best cost, best design, constraint values, feasibility and the complete ordered list of objective evaluations. `best_overall` holds the lowest-cost feasible trial. The script will not overwrite an existing `trial_results.json`. The full results file is archived on Zenodo (see the main README).

## Analysis

Run `Analyze.ipynb` in the directory containing `trial_results.json`. It prints the best feasible design and a trial summary and writes `best_so_far_filtered.png` (convergence), `algorithm_optimum_cost_barh.png` (comparison with literature results) and `pca_algorithm_parameters_adjusted.png` (PCA of optimized designs). The notebook requires `adjustText`; `Helvetica.ttf` beside the notebook is used for the figure font if present.
