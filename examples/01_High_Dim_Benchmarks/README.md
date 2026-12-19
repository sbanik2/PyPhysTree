# High-Dimensional Optimization Benchmarks

Benchmark experiments for F1–F23, including shifted and rotated functions, cMCTS configurations, and baseline optimizers.

## Files

- `Trial_functions.py` — Benchmark test functions.
- `optimizers.py` — Optimization algorithm implementations.
- `paper_settings.yaml` — Experimental configurations and hyperparameters.
- `run_benchmarks.py` — Runs the benchmark experiments.
- `results.jsonl` — Saved benchmark results.
- `analyze_results.ipynb` — Generates performance tables and figures.
- `report.log` — Execution log.

## Usage

Run the benchmarks:

```bash
python run_benchmarks.py --seeds 30 --budget 20000 --jobs 20 --out results.jsonl
```

Include shifted and rotated functions:

```bash
python run_benchmarks.py --include-shifted --seeds 30 --budget 20000 --jobs 20 --out results.jsonl
```

Analyze the results:

```bash
jupyter notebook analyze_results.ipynb
```

The analysis notebook reads `results.jsonl` and generates the benchmark tables and figures.