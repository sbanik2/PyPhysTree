# Tersoff potential fitting for Al nanoclusters

Fits the 13 parameters of a Tersoff potential for Al nanoclusters to DFT energies and forces in three stages: MCTS search on the training set, selection of the best candidates on the validation set, and simplex refinement on the training set. The test set is used only for the final assessment.

Energies and forces are computed with a Numba implementation of the LAMMPS `pair_style tersoff` form (`m = 1`), so LAMMPS is not needed. Clusters are treated as isolated; the few periodic bulk structures keep their periodic cell.

## Files

| File | Content |
| :--- | :--- |
| `settings.yaml` | Parameter bounds, objective weights, MCTS and logistic-sampler settings, selection and simplex settings, file names |
| `fit.py` | MCTS search on `data_train.xyz`, then selection on `data_validation.xyz`; writes `params_best.txt` |
| `simplex.py` | Nelder–Mead refinement of `params_best.txt` on `data_train.xyz`; prints train/validation/test errors and writes `final_params.txt` and `final.tersoff` |
| `parity_all.py` | Energy and force parity plots for train, validation and test (`parity_all.png`) |
| `data_train.xyz`, `data_validation.xyz`, `data_test.xyz` | DFT data: 2,789 / 598 / 597 structures, stratified by energy per atom, force magnitude and cluster size |
| `params_best.txt`, `final_params.txt`, `final.tersoff` | Parameters selected after the MCTS stage, after the simplex, and the final potential in LAMMPS format |

Parameter order: `gamma, lambda3, c, d, h, n, beta, lambda2, B, R, D, lambda1, A`.

## Settings

| Setting | Value |
| :--- | :--- |
| Objective (MCTS) | `(100 · MSE_E + 1000 · MSE_F) · 10`, energies per atom, on all training structures |
| Sampler | logistic (MCTS-L), paper logistic settings (`global_mix = 0.5`, `global_model = "repo"`, `n_rbf = 50`) |
| Trees / top-k | 20 / 5 |
| α / δ (drop factor) / C_min | 0.1 / 0.9 / 0.1 |
| a range / b₀ | [0.008, 0.08] / 0.5 |
| Evaluation budget | 20,000 |
| Seed | 2026 |
| Selection | best 50 distinct candidates, ranked by `MAE_E + MAE_F` on the validation set |
| Simplex | ±20% around `params_best.txt`, at most 5,000 evaluations, objective `1000 · MSE_E + 100 · MSE_F` |

## Run

Run from this directory, in order:

```bash
python fit.py
python simplex.py
python parity_all.py
```

`fit.py` prints a status line every 100 evaluations and writes every evaluation to `dumpfile.dat`; `simplex.py` does the same in `dumpfile_simplex.dat`. Set `NUMBA_NUM_THREADS` to the number of cores to use.

## Results

| Set | Structures | E MAE (meV/atom) | E RMSE (meV/atom) | F MAE (meV/Å) | F RMSE (meV/Å) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Train | 2,789 | 46.85 | 60.77 | 201.05 | 280.97 |
| Validation | 598 | 48.84 | 63.68 | 196.67 | 282.24 |
| Test | 597 | 48.11 | 64.52 | 197.52 | 263.25 |

These are the errors of `final_params.txt`. `parity_all.py` uses `Helvetica.ttf` from this directory for the figure font if it is present (it is not distributed with the repository) and the Matplotlib default font otherwise.
