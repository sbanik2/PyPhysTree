# Welded-joint MCTS — parallel independent trials

This is the welded-joint analogue of the pressure-vessel runner, using the original `4D.py` engineering model and search settings and the updated logistic sampler from the supplied `Design_optimize(1).py`.

## Run

From your welded-joint example directory, with the updated `lgtree` package importable:

```bash
python -u Design_optimize.py --trials 30 --workers 30 --seed-base 2026
```

Use as many workers as your actual CPU allocation permits. Short smoke test:

```bash
python -u Design_optimize.py --trials 2 --workers 2 --seed-base 2026
```

Defaults: 30 independent trials (paper protocol); 15,000 objective evaluations per trial; 20 trees; `alpha=0.5`; `top_k=4`; `drop_factor=0.7`; `a_min=0.008`, `a_max=0.08`; `explore_constant_min=0.2`; `target=0.0`; updated logistic sampler with `global_mix=0.5`, `adapt_mix=False`.

## Output

Only **`trial_results.json`** persists in the current directory. It contains each trial's seed, best cost, best parameter vector `[h, l, t, b]`, seven constraint residuals, feasibility, and a complete ordered `evaluations` list (parameter vector, objective score, residuals, feasibility for every evaluated candidate). It also includes `best_overall`, the lowest-cost feasible trial. Every trial is executed in an automatically deleted temporary working directory; no persistent `trials/`, `dumpfile.dat`, or `used_seeds.txt` is created.

The script updates the JSON after each completed trial so finished results survive a later trial failure. It will **not overwrite** an existing `trial_results.json`; preserve or move previous results first.

The original `4D.py` objective and seven constraints are retained. Designs violating any constraint receive its original `1e10` penalty. The search bounds remain `[0.1,0.1,0.1,0.1]` through `[2,10,10,2]`, and the evaluation budget remains unchanged. The optimizer's temporary files, if any, are discarded after each trial.

## Analysis and paper figures

Open `Analyze.ipynb` in the same directory as `trial_results.json`, then choose **Run All**. It reads every objective evaluation from the JSON and prints the best feasible four-parameter design and a trial summary. The original convergence plot retains its **10,000-evaluation cutoff**; the MCTS cost and design parameters in the comparison table are obtained from the **best full-trial result**, up to 15,000 evaluations.

The notebook embeds all non-MCTS rows from the uploaded `algorithms_data(1).csv` unchanged. It dynamically replaces only the MCTS row (cost, `h`, `l`, `t`, `b`) with the best feasible solution from `trial_results.json`. No external comparison CSV is needed to execute it.

The original plotting cells are preserved: convergence **6×4 in**, algorithm comparison **7×5 in**, PCA **5×4 in**, including their original color and annotation settings. They save the paper plots as `best_so_far_filtered.png`, `algorithm_optimum_cost_barh.png`, and `pca_algorithm_parameters_adjusted.png` at the original **300 DPI** and display them in Jupyter.

Notebook dependencies: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, and `adjustText`; optional local `Helvetica.ttf` restores the original custom font (otherwise a standard fallback is used). To install the annotation package in your Jupyter environment: `%pip install adjustText`. Do not redistribute the font file. The notebook does not write `dumpfile.dat`.

## Verification

The optimizer's welded-joint objective and all seven constraints were numerically checked against the supplied original `4D.py` at feasible and infeasible parameter vectors. Its MCTS call arguments match the available newer `lgtree.run_optimisation_mcts` signature, and the parallel trial/result-serialization logic was checked using a short mocked optimizer run. The analysis notebook executed successfully against a synthetic two-trial JSON and produced the original three figure filenames. A full production MCTS job has **not** been executed in this environment.

## Inspect results

```python
import json
import pandas as pd
with open('trial_results.json') as f:
    results = json.load(f)
print(results['best_overall'])
display(pd.DataFrame(results['trials'][0]['evaluations']).head())
```

Requires NumPy and the current `lgtree` implementation. The script uses Python multiprocessing with `spawn`; run it as a `.py` file (not as a Jupyter cell).
