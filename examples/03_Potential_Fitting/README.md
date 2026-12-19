# 03 — Interatomic potential fitting (Al Tersoff)

Fits the 13 parameters of a Tersoff potential for Al nanoclusters to DFT energies and forces with a three-stage workflow: MCTS search, candidate selection on a validation set, and simplex refinement. The test set is used only for the final assessment.

## Directory

```text
03_Potential_Fitting/
├── settings.yaml          # bounds, algorithm settings, file names, split seed
├── prepare_data.py        # deterministic train/validation split
├── fit.py                 # tree search on the fit subset, appends dumpfile.dat
├── phys_utils.py          # ASE/LAMMPS Tersoff energy/force evaluator
├── 2_filter.py            # selects candidates using validation.xyz ONLY
├── 3_simplex.py           # final Nelder–Mead refinement on fit subset
├── Analysis.ipynb         # final train/test parity and errors
├── FindBestEng.py         # optional convergence trace
├── train.xyz              # training dataset
└── test.xyz               # held-out test dataset
```

`train_fit.xyz` and `validation.xyz`, parameter text files, Tersoff files, dump files, and logs are generated when running.

## Requirements

Install PyPhysTree from the repository (e.g., `pip install -e .` from its root), and have `numpy`, `scipy`, `PyYAML`, `ase`, `scikit-learn`, `pyDOE` and a **LAMMPS Python installation with the Tersoff pair style**. ASE `LAMMPSlib` requires a functioning `lammps` Python module; installing only the `lammps` executable is not sufficient. Depending on your HPC environment, LAMMPS may need to be supplied using a module or conda environment.

Execute these commands **serially from this directory** (the evaluator writes a shared `generated.tersoff` file and is not safe for independent concurrent fitting processes in one working directory):

```bash
python prepare_data.py
python fit.py
python 2_filter.py
python 3_simplex.py
jupyter notebook Analysis.ipynb
```

Optional: `python FindBestEng.py` to generate `plot.mcts` from the simplex dump.

## Scientific and reproducibility details

- Parameter order: `gamma, lambda3, c, d, h, n, beta, lambda2, B, R, D, lambda1, A` (13 parameters). The Tersoff integer `m=1` remains fixed.
- The search uses 20 trees, top 10 local candidates, `alpha=0.08`, drop factor `0.9`, nominal 20,000 search-level evaluations, and 800 energy-stratified structures per objective call. Objective is `(1000*MSE_energy + MSE_force)*10`.
- The logistic sampler settings are listed in `settings.yaml` (`global_mix=0.5`, 50 node RBFs, six bootstrap proposals).
- `train.xyz` is deterministically split 80% fit / 20% validation using seed 2026. The first stage and simplex only use `train_fit.xyz`; the shortlist selection in `2_filter.py` uses `validation.xyz`. `test.xyz` is used **only** in `Analysis.ipynb` for final evaluation.
- `fit.py` seeds NumPy and Python's `random` module to 2026. Numerical determinism is not guaranteed by this alone if underlying LAMMPS, BLAS, or threading behavior differs.
- The simplex variation bounds handle the negative parameter `h`.
- `mcts.eval_cutoff` is an MCTS search-level budget. Actual raw LAMMPS energy/force calculations can greatly exceed that count due to 800-structure subsampling and per-node evaluation.

## Important limitations

The evaluator creates a LAMMPS calculator for each candidate parameter set and writes a shared `generated.tersoff` file; **do not run multiple fitting jobs simultaneously in this directory**.

The optimizer writes intermediate files (`mcts.log`, dump files, parameters, `generated.tersoff`). For repeat runs, archive the outputs first; `fit.py` overwrites `dumpfile.dat` and `3_simplex.py` overwrites `dumpfile_simplex.dat`.
