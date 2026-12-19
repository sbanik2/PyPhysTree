# High-Dimensional Optimization Benchmarks

Benchmark experiments for F1–F23, including shifted and rotated functions, MCTS configurations, and baseline optimizers.

## Files

- `Trial_functions.py` — Benchmark test functions.
- `optimizers.py` — Optimization algorithm implementations.
- `paper_settings.yaml` — Experimental configurations and hyperparameters.
- `run_benchmarks.py` — Runs the benchmark experiments.
- `results.jsonl` — Benchmark results written by the run (the paper results are archived on Zenodo).
- `analyze_results.ipynb` — Generates performance tables and figures.
- `report.log` — Execution log written by the run.

## Usage

Run the benchmarks:

```bash
python run_benchmarks.py --seeds 30 --budget 20000 --jobs 20 --out results.jsonl
```

Include shifted and rotated functions:

```bash
python run_benchmarks.py --include-shifted --seeds 30 --budget 20000 --jobs 20 --out results.jsonl
```

Each method runs with seeds 0–29 (one independent run per seed) and a hard budget of 20,000 objective evaluations. Shifted and rotated instances use the fixed transformation seed `instance_seed: 1234` in `paper_settings.yaml`.

Analyze the results:

```bash
jupyter notebook analyze_results.ipynb
```

The analysis notebook reads `results.jsonl` and generates the benchmark tables and figures.