# Component ablation study

One-component-at-a-time ablation of PyPhysTree on the 23 analytical benchmark functions. The functions are defined in `ablation_run.py`, and the family-specific tree settings used in the paper are stored in `ablation_settings.yaml`. The runner locates the parent `lgtree/` package automatically.

## Protocol

23 functions × 12 configurations × 30 independent seeds (0–29) = **8,280 runs**, each with **20,000 objective evaluations**. The 12 configurations are the logistic and hypersphere samplers, each as the full method and with one of five components removed:

| Configuration | Component removed |
| :--- | :--- |
| `no depth scaling` | depth-dependent window scaling |
| `no adaptive b` | adaptive window update between local batches (`alpha = 0`, `drop_factor = 1`) |
| `no LHS roots` | Latin hypercube root initialization |
| `one tree` | tree population (a single tree for global and local search) |
| `global only` | local refinement (global trees are restarted instead) |

The logistic configurations use the paper logistic settings (`global_mix = 0.5`, `global_model = "repo"`). The `selected_hyperparameters` section of `ablation_settings.yaml` contains the per-function tree settings of the main comparison, not the fixed setting.

## Run

```bash
python -u ablation_run.py --preset full --jobs 30 --out ablation_results.jsonl
```

`--jobs` sets the number of local processes. The runner writes one line per completed run to `ablation_results.jsonl` and resumes from an existing file, skipping completed runs.

## Analysis

Run all cells of `ablation_analysis.ipynb`. It checks that all 8,280 runs are present with the full evaluation budget and seed coverage, then writes:

- `ablation_heatmap.png` and `ablation_heatmap.pdf`
- `ablation_tables.tex` (category-averaged departures and per-function median gaps)

The notebook stops if any run is missing.

## Notes

- Each record in `ablation_results.jsonl` stores the configuration, sampler settings, seed, final best value, runtime and convergence checkpoints.
- Dependencies are listed in the repository `requirements.txt`.
