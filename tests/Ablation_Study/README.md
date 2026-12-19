# 05 — Component ablation study (standalone)

Place this directory anywhere **inside the updated PyPhysTree repository**, such as `tests/ablation/`. The runner finds the parent `lgtree/` automatically. No benchmark-runner or extra `Trial_functions.py` / `table_params.tex` file is required: the 23 functions are embedded in `ablation_run.py`, and the **paper-selected, family-specific** tree hyperparameters from `table_params.tex` are stored in `ablation_settings.yaml`.

## Experiment protocol

The full experiment is 23 functions × 12 ablation variants × 30 independent seeds = **8,280 runs**, each at **20,000 objective evaluations**. The 12 variants are logistic or hypersphere, each with the base configuration and five independent component removals: no depth scaling, no adaptive b, no Latin-hypercube roots, one-tree population, and global-only search. The logistic mode directly uses the revised unified repository sampler (`global_mix: 0.5`), with no monkeypatching. The global/local phase and other component ablations follow the uploaded source implementation.

The `selected_hyperparameters` YAML section transcribes the original family-specific Logistic/Hypersphere columns from the source `table_params.tex`. Do not conflate these *selected* parameters with the universal fixed setting.

## Run on the cluster

From this directory, activate your PyPhysTree environment and run:

```bash
python -u ablation_run.py --preset full --jobs 30 --out ablation_results.jsonl
```

The runner writes only `ablation_results.jsonl` and resumes complete matching runs. It does **not** spawn 30 SLURM jobs; `--jobs 30` means up to 30 local processes. Request sufficient cores in an allocated compute node before launching. For a less heavily contended run, use fewer jobs.

## Analysis and publication outputs

Open `ablation_analysis.ipynb` and run all cells. It checks all **8,280** records, validation of the per-run evaluation count and seed coverage, then writes:

- `ablation_heatmap.png` and `ablation_heatmap.pdf`
- `ablation_tables.tex` (summary departure and per-function median-gap tables)

The notebook stops if results are incomplete; it does not silently create publication figures from a partial experiment. Nothing is recomputed by the analysis notebook.

## Important notes

- This refactoring changes the original uploaded runner's copied `PaperPerturbate` / `MixPerturbate` implementation to the revised repository `Perturbate` via `sampling_mode='logistic'` and `logistic_kwargs`. This means **the new experimental results may differ from the archived historical ablation data** even with the same seeds.
- The `no_adaptive_b` ablation freezes the search-window adaptation (`alpha=0`, `drop_factor=1`), not the logistic sampler's `adapt_mix` option.
- The `global_only` variant continues restarting global trees rather than invoking local refinement.
- `ablation_results.jsonl` contains runtime and checkpoint information, alongside final best scores, with one line per completed run. Older cached output files are not included.
- Dependencies: numpy, PyYAML, scipy, scikit-learn, pyDOE/pydoe, pandas, matplotlib, ASE as required by your PyPhysTree installation.

**Protocol clarification:** The originally uploaded script advertises a `full` preset with 10 seeds, but the accompanying archived `ablation_mix.jsonl` has 30 seeds (0–29) for all 276 method–function combinations, each at 20,000 evaluations. This clean release follows the **actual 30-seed historical dataset**.
