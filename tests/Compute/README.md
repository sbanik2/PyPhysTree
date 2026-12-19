# PyPhysTree — computational overhead profiling

This directory is the **standalone cost study** described in the reviewer response. It is **not** the main F1–F23 benchmark suite. `cost_run.py` does not import `run_all.py`, `Trial_functions.py`, or `table_params.tex`.

## Directory

```text
PyPhysTree/
├── lgtree/                 # revised, unified Perturbate sampler (existing repo)
└── tests/
    └── compute/
        ├── cost_run.py
        ├── paper_settings.yaml
        ├── cost_analysis.ipynb
        └── README.md
```

You may place `compute` at `examples/compute/` instead; the script searches ancestors for the installed `lgtree/` source. Python dependencies are the updated repository's existing `numpy`, `scipy`, `scikit-learn`, `pyDOE`, `PyYAML`, `pandas`, and `jupyter`.

## Reviewer-response experiment

- Function: F1 (Sphere), bounds -100 to +100, dimensions **30** and **100**
- Samplers: unified logistic c-MCTS (`global_mix=0.5`) and hypersphere c-MCTS
- Seeds: **5** per method/dimension cell (0–4)
- Evaluations: **4,000** calls per run
- Total runs: **20**
- Each profiling measurement: **fresh Python subprocess**
- The *reported* measurements were **sequential**. Use `--jobs 1` for the corresponding timing protocol.
- F1 tree hyperparameters retained from `table_params.tex`: `ntrees=20`, `top_k=1`, `alpha=0.5`, `drop_factor=0.95`, `explore_constant_min=0.1` for both modes.

## Execute

From `tests/compute` or `examples/compute`:

```bash
python -u cost_run.py
```

Or, if throughput matters more than timing comparability:

```bash
python -u cost_run.py --jobs 30
```

Note: there are only 20 runs; `--jobs 30` executes at most 20 concurrent processes. This changes CPU contention, wall times, and memory comparisons. Running on a shared login node can also yield noisy timings and may violate site usage policies.

To summarize after completion:

```bash
jupyter notebook cost_analysis.ipynb
```

Run all notebook cells. The notebook **reads `cost_results.jsonl` and writes `cost_table_response.txt`**, a text table with the same column definitions and layout as the reviewer response. It also shows a comparison with the published reference values; **the exported table uses only measurements made in your current runs**.

## Outputs and reproducibility

The runner only writes `cost_results.jsonl`. It records per-seed timings, fit counts, peak RSS, target hits, sampler settings, and measurement protocol. The notebook writes `cost_table_response.txt`. Both are omitted from the clean ZIP.

The runner skips completed records **only when budget, target, and parallel job count match**. For a new measurement protocol, choose a fresh output, e.g. `--out cost_results_parallel.jsonl`. Running the same job count and settings again resumes missing seeds. A mixed-protocol results file will be rejected by the analysis notebook due to duplicate keys.

For strictly comparable timing, avoid running the cost experiments simultaneously. Profiling source version, software environment, host activity, and machine specifications can all change measured overhead; the original table numbers are reference measurements, not hard-coded outcomes.
