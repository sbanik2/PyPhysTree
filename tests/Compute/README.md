# Computational overhead profiling

Measures the optimizer's own overhead, separately from the cost of objective evaluations, for the logistic and hypersphere samplers.

## Protocol

| Setting | Value |
| :--- | :--- |
| Function | F1 (Sphere), bounds [−100, 100] |
| Dimensions | 30 and 100 |
| Samplers | logistic (MCTS-L, paper logistic settings) and hypersphere (MCTS-H) |
| Seeds | 0–4 per sampler and dimension (20 runs in total) |
| Evaluations per run | 4,000 |
| Tree settings | `ntrees = 20`, `top_k = 1`, `alpha = 0.5`, `drop_factor = 0.95`, `explore_constant_min = 0.1` |
| Execution | sequential; each run in a fresh Python process |

All settings are read from `paper_settings.yaml`.

## Run

```bash
python -u cost_run.py
```

This reproduces the sequential timing protocol used for the reported table. `--jobs N` runs several measurements in parallel; timings obtained that way are affected by CPU contention and are not comparable to the sequential protocol. Run on a dedicated compute node for stable timings.

## Analysis

Run all cells of `cost_analysis.ipynb`. It reads `cost_results.jsonl`, checks the protocol and writes:

- `cost_table_response.txt` and `cost_table_response.tex`: measured wall time, overhead per evaluation, surrogate-fitting share and memory
- `cost_table.tex`: optimizer overhead as a percentage of total run time for hypothetical evaluation costs of 1 ms, 1 s, 1 min and 1 h

## Output

`cost_results.jsonl` contains one record per run with timings, fit counts, peak memory, best error and the sampler settings. The runner skips runs that are already complete with the same budget, target and job count; use a new `--out` file for a different protocol.
