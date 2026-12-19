# Pressure-vessel MCTS — parallel independent trials

Run from the example directory with your updated MCTS package available on the Python path:

```bash
python -u Design_optimize.py --trials 13 --workers 13 --seed-base 2026
```

For a short smoke test:

```bash
python -u Design_optimize.py --trials 2 --workers 2 --seed-base 2026
```

**Output:** only `trial_results.json` in the current directory. It records all completed trials, their seeds, best costs, parameter vectors `[T_s, T_h, R, L]`, constraint residuals, feasibility flags, and the overall best feasible trial. **Every trial also has an `evaluations` array** containing every objective call in chronological order (`eval`, `parameters`, `score`, `feasible`, `constraints`), equivalent to keeping the full `dumpfile.dat` trajectory inside the JSON. Each trial also records `n_evaluations_recorded`. The JSON can be large: 13 trials × up to 15,000 evaluations produce up to 195,000 entries. `Analysis.ipynb` reads that JSON, displays the trial table and prints the best solution. No persistent `trials/`, `dumpfile.dat`, `used_seeds.txt`, plots, or reports are created by this script. Temporary per-worker scratch files are automatically removed when each trial finishes.

Each trial retains the original objective, constraints, parameter bounds, 15,000-evaluation budget, 20 trees, and newer logistic sampler settings (including `global_mix=0.5`). Only trial orchestration and output handling were changed.

The script refuses to overwrite an existing `trial_results.json`. To start a new experiment, move or remove that JSON intentionally first. Existing unrelated files and any preexisting `trials/` folder are left untouched. Run on a compute node with enough allocated CPU resources for the requested workers.

To examine a complete trajectory in Jupyter without writing another file:

```python
import json, pandas as pd
result = json.load(open("trial_results.json"))
df = pd.DataFrame(result["trials"][0]["evaluations"])
display(df.head())
```

This only applies to new runs with the updated script. An existing `trial_results.json` containing only final results cannot reconstruct discarded objective evaluations. Preserve or rename that JSON before starting a fresh run (the script refuses to overwrite it).
