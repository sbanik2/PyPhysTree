<a name="readme-top"></a>

[![CI][ci-shield]][ci-url]
[![arXiv][arxiv-shield]][arxiv-url]
[![DOI][doi-shield]][doi-url]
![Python][python-shield]
[![License][license-shield]][license-url]
![Commit][commit-shield]
![Size][size-shield]

# PyPhysTree

<p align="justify"><b>Physics-Informed Tree Search for High-Dimensional Computational Design.</b> PyPhysTree adapts Monte Carlo Tree Search (MCTS), traditionally used for discrete decisions, to continuous, high-dimensional black-box optimization in science and engineering: problems where gradients are unavailable, each evaluation is expensive (DFT, MD, FEM or an experimental surrogate), and the objective landscape is rugged or multimodal.</p>

## Table of Contents
- [Introduction](#introduction)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Applications](#applications)
- [Repository structure](#repository-structure)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation](#citation)
- [License](#license)

## Introduction

This repository implements the method described in *"Physics-Informed Tree Search for High-Dimensional Computational Design"* ([arXiv:2601.06444](https://arxiv.org/abs/2601.06444)). Three ideas make tree search work in continuous spaces:

1. **Continuous action space**: hypersphere sampling around tree nodes, with Latin hypercube sampling for root initialization.
2. **Directional learning**: an optional logistic-surrogate sampler that learns promising step directions and step lengths from node-local and tree-wide rollout histories (`sampling_mode="logistic"`).
3. **Hierarchical search**: a population of global trees with depth-dependent window scaling, followed by repeated local refinement batches with an adaptive search window.

<p align="center"><img src="docs/figures/overview.png" alt="Continuous MCTS: tree stages, discrete-to-continuous actions, depth-dependent window scaling and hierarchical global/local tree batches" width="780"></p>

<p align="center"><sub>(a) MCTS stages, (b) from discrete to continuous actions, (c) depth-dependent window scaling within a tree, (d) global and local tree batches on a continuous landscape.</sub></p>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## How it works

Two sampling modes are available:

| Mode | Paper name | Description |
| :--- | :--- | :--- |
| `sampling_mode="hypersphere"` | MCTS-H | Uniform random steps inside a hypersphere around the node |
| `sampling_mode="logistic"` | MCTS-L | Steps proposed by learned logistic surrogates (below), with hypersphere steps as fallback |

### Logistic surrogate sampler (MCTS-L)

The logistic sampler combines two surrogates, each made of two logistic regressions: one predicting the probability of improvement from the step **direction** (sign pattern of the displacement), and one from the step **length** (expanded in Gaussian radial basis functions, RBFs).

| Surrogate | Learns from | Step-length features |
| :--- | :--- | :--- |
| **Local** | the rollout history of the current node | `n_rbf` = 50 RBFs on the step length normalized by the current search radius (width set by `rbf_relative` = 1.5) |
| **Global** | a rolling window of the last `global_window` = 100 outcomes pooled across all nodes of the tree | 10 RBFs on the unnormalized step length in reduced coordinates |

For each proposal at an initialized node, the global surrogate is chosen with probability `global_mix` = 0.5; otherwise the local surrogate is chosen with probability `p_logistic` = 0.5, and a hypersphere step is used in the remaining cases. The nominal proposal probabilities are therefore 0.5 (global), 0.25 (local) and 0.25 (hypersphere). The first `n_boot` = 6 trials of each node use fixed heuristic directions to bootstrap the local history. Histories are kept per tree and are not carried between hierarchical batches.

All results in the paper use the following logistic settings. **Pass them explicitly** through `logistic_kwargs`, as the library defaults differ:

```python
PAPER_LOGISTIC = {
    "n_rbf": 50,
    "rbf_width": 1.0,
    "rbf_relative": 1.5,
    "retrain_after": 5,
    "n_boot": 6,
    "p_logistic": 0.5,
    "p_reverse": 0.05,
    "grid": 2001,
    "global_mix": 0.5,
    "global_model": "repo",
    "global_window": 100,
    "global_retrain": 5,
    "unit_steps": False,
    "adapt_mix": False,
    "window": 0,
}
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Installation

The code is tested with **Python 3.12**. Use Python 3.12 for the full environment: `numpy<2.0` is required, and NumPy 1.x has no wheels for Python 3.13 or newer.

The core optimizer needs only standard pip packages. The **crystal structure (02)** example additionally requires **LAMMPS with its Python module** and **MPI**, which are best installed with conda.

```bash
# 1. Create the environment (LAMMPS and OpenMPI are only needed for example 02)
conda create -n PyPhysTree -c conda-forge python=3.12 lammps "openmpi<5.0"
conda activate PyPhysTree

# 2. Get the code
git clone https://github.com/sbanik2/PyPhysTree.git
cd PyPhysTree

# 3. Install Python dependencies and the package
pip install -r requirements.txt
pip install -e .
```

To use only the optimizer (no examples), `pip install -e .` in any Python 3.10–3.12 environment is sufficient.

Check the installation:

```bash
python -c "from lgtree import run_optimisation_mcts; print('PyPhysTree OK')"
python -c "import lammps; print('LAMMPS OK')"   # only needed for example 02
```

> **Note on reproducibility:** a run is reproducible when both `random.seed(s)` and `np.random.seed(s)` are set before calling the optimizer, as all example scripts do. `pyDOE` is pinned to `0.3.8` because in newer releases (`>=0.9`) `lhs()` uses its own unseeded random generator, so the Latin-hypercube root points are no longer fixed by `np.random.seed`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Quick start

`run_optimisation_mcts` minimizes any scalar objective. The objective returns a tuple `(parameters, score)`; the returned parameters may differ from the input when a local relaxation is applied inside the evaluator.

```python
import logging
import random
import numpy as np
from lgtree import run_optimisation_mcts

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def my_objective(x):
    """Sphere function. Returns (possibly relaxed) parameters and the score to minimize."""
    score = float(np.sum(np.asarray(x) ** 2))
    return x, score

lb = [-5.0] * 5
ub = [5.0] * 5

# Seed both generators for reproducible runs: the logistic sampler also uses Python's `random`
random.seed(0)
np.random.seed(0)

min_score, best_params = run_optimisation_mcts(
    objfunc=my_objective,
    logger=logger,
    lb=lb, ub=ub,                # search bounds
    ntrees=5,                    # number of global trees
    top_k=2,                     # trees kept for local refinement
    n_total_evals=1000,          # evaluation budget
    sampling_mode="logistic",    # "logistic" (MCTS-L) or "hypersphere" (MCTS-H)
    logistic_kwargs=PAPER_LOGISTIC,  # paper settings, defined above
)

print(f"Best score: {min_score}")
```

See `lgtree/lgtree.py` for the full list of settings (window scaling `a_min`, `a_max`, `b0`; local-window update `alpha`, `aggressive_drop_factor`; exploration constant) and `lgtree/utils.py` for the sampler. With `sampling_mode="hypersphere"`, `logistic_kwargs` is ignored.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Applications

### High-dimensional benchmarks
23 analytical functions (F1–F23) against WOA, PSO, CMA-ES, DE, (1+1)-ES, Powell, random search and CMA+Powell, with 30 runs and 20,000 evaluations per method. MCTS-L has the best average rank (1.96) and the most first-place finishes (10). [`examples/01_High_Dim_Benchmarks`](./examples/01_High_Dim_Benchmarks)

<p align="center"><img src="docs/figures/benchmark.png" alt="Benchmark convergence, radial comparison of optimizers and average ranks" width="760"></p>


### Crystal structure search
Structure search from nanoclusters to bulk crystals, here the bulk Si demonstration with LAMMPS. The full workflow is part of the [CASTING](https://github.com/sbanik2/CASTING) framework. [`examples/02_Crystal_Structure`](./examples/02_Crystal_Structure)

<p align="center"><img src="examples/02_Crystal_Structure/convergence_plot.png" alt="Energy convergence for the bulk Si structure search" width="520"></p>


### Interatomic potential fitting
A 13-parameter Tersoff potential for Al nanoclusters fitted to DFT energies and forces, with separate training, validation and test sets. [`examples/03_Potential_Fitting`](./examples/03_Potential_Fitting)

<p align="center"><img src="examples/03_Potential_Fitting/parity_all.png" alt="Energy and force parity plots for the training, validation and test sets" width="760"></p>


### Constrained engineering design
Welded beam and pressure vessel, 30 runs each with one fixed tree setting. [`examples/04_Continuum_Design`](./examples/04_Continuum_Design)

<p align="center">
  <img src="examples/04_Continuum_Design/Welded_joint/best_so_far_filtered.png" alt="Welded beam best-so-far cost over 30 runs" width="48%">
  <img src="examples/04_Continuum_Design/Pressure_vessel/algorithm_optimum_cost_barh.png" alt="Pressure vessel cost compared with literature optimizers" width="48%">
</p>


### Design with an experimental surrogate
Energy-absorbing cylindrical shells: a surrogate trained on experimental measurements (Snapp et al., *Nat. Commun.* 2024) with the top 5% of geometries withheld, and retrospective rediscovery of those geometries. [`examples/05_Experimental_surrogate`](./examples/05_Experimental_surrogate)

<p align="center">
  <img src="examples/05_Experimental_surrogate/styled_contour_outputs/05_Experimental_surrogate_predicted_vs_actual_contours_styled.png" alt="Predicted and measured efficiency landscapes" width="60%">
  <img src="examples/05_Experimental_surrogate/rediscovery_convergence.png" alt="Fraction of runs that rediscover withheld top-5% geometries" width="60%">
</p>


<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Repository structure

```text
PyPhysTree/
├── lgtree/                          # Core source code
│   ├── lgtree.py                    # Main driver: global/local hierarchical batches
│   ├── MCTS.py                      # Continuous MCTS engine
│   └── utils.py                     # Hypersphere and logistic-surrogate samplers
├── examples/                        # Paper applications
│   ├── 01_High_Dim_Benchmarks/      # F1–F23, shifted/rotated functions, baselines
│   ├── 02_Crystal_Structure/        # Crystal structure search (LAMMPS)
│   ├── 03_Potential_Fitting/        # Tersoff potential fitting for Al clusters
│   ├── 04_Continuum_Design/         # Welded beam and pressure vessel design
│   └── 05_Experimental_surrogate/   # Design with an experimentally trained surrogate
├── tests/
│   ├── Ablation_Study/              # One-component-at-a-time ablation
│   └── Compute/                     # Optimizer overhead profiling
├── requirements.txt
└── setup.py
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Reproducing the paper

Each directory has its own `README.md` with the exact commands, settings and analysis notebook.

| Directory | Application | Paper results |
| :--- | :--- | :--- |
| [`01_High_Dim_Benchmarks`](./examples/01_High_Dim_Benchmarks) | Analytical benchmarks | Table 1, Figure 3; Supplementary Sections 1–3 (Supplementary Tables 2–4, Supplementary Figures 2–3). MCTS vs. WOA, PSO, CMA-ES, DE, (1+1)-ES, Powell, random search and CMA+Powell, including shifted/rotated functions. |
| [`02_Crystal_Structure`](./examples/02_Crystal_Structure) | Materials structure search | Figure 4. Demonstration on bulk Si (10% bounds); the full workflow is part of the CASTING framework. Requires LAMMPS. |
| [`03_Potential_Fitting`](./examples/03_Potential_Fitting) | Interatomic potential design | Figure 5. Tersoff fitting for Al nanoclusters with train/validation/test separation. |
| [`04_Continuum_Design`](./examples/04_Continuum_Design) | Constrained engineering design | Figure 6, Table 2. Welded beam and pressure vessel, 30 runs each with the fixed tree setting. |
| [`05_Experimental_surrogate`](./examples/05_Experimental_surrogate) | Experimental design | Figure 7; Supplementary Section 10 (Supplementary Table 10, Supplementary Figure 8). Retrospective rediscovery of withheld high-performing geometries. |
| [`tests/Ablation_Study`](./tests/Ablation_Study) | Component ablation | Supplementary Section 4 (Supplementary Table 5, Supplementary Figure 4). |
| [`tests/Compute`](./tests/Compute) | Optimizer overhead | Supplementary Section 5 (Supplementary Table 6). |

Independent runs use consecutive integer seeds: 0–29 for the benchmarks, ablation study and experimental surrogate, 0–4 for the overhead profile, and 2026–2055 for the two design problems. Runs are deterministic for a given seed. Unless stated otherwise in an example's README, each run has a hard budget of 20,000 objective evaluations.

### Large result files

Run-level result files too large for GitHub (e.g., full evaluation trajectories) are archived on Zenodo: **https://doi.org/10.5281/zenodo.25468269**

Download and unzip the archive in the repository root to restore the original paths under `examples/`. These files are only needed to re-run the analysis notebooks without repeating the optimization.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Citation

If you use **PyPhysTree** in your research, please cite:

```bibtex
@article{banik2026physics,
  title   = {Physics-Informed Tree Search for High-Dimensional Computational Design},
  author  = {Banik, Suvo and Loeffler, Troy D. and Chan, Henry and Manna, Sukriti and Yildiz, Orcun and Peterka, Tom and Sankaranarayanan, Subramanian},
  journal = {arXiv preprint arXiv:2601.06444},
  year    = {2026}
}
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under the MIT License. See [LICENSE](./LICENSE).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- badges -->
[ci-shield]: https://github.com/sbanik2/PyPhysTree/actions/workflows/python-package-conda.yml/badge.svg
[ci-url]: https://github.com/sbanik2/PyPhysTree/actions/workflows/python-package-conda.yml
[arxiv-shield]: https://img.shields.io/badge/arXiv-2601.06444-b31b1b.svg
[arxiv-url]: https://arxiv.org/abs/2601.06444
[doi-shield]: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25468269-blue
[doi-url]: https://doi.org/10.5281/zenodo.25468269
[python-shield]: https://img.shields.io/badge/python-3.10--3.12-blue
[license-shield]: https://img.shields.io/github/license/sbanik2/PyPhysTree
[license-url]: ./LICENSE
[commit-shield]: https://img.shields.io/github/last-commit/sbanik2/PyPhysTree
[size-shield]: https://img.shields.io/github/repo-size/sbanik2/PyPhysTree
