# Blind top-5% experimental geometry rediscovery

## Exact protocol

- Original Snapp et al. campaign data: `data/CampaignData.csv` (two metadata rows skipped, `Valid > 0`).
- Use `TargetHeight`, `WallThickness`, `AveragePerimeter`, `x1`–`x8` as 11 geometric inputs, plus `Modulus`, `PlateauStrength` as material descriptors.
- **Before all model training**, rank distinct 11D geometries by mean experimentally measured `CriticalEfficiency` across their observations. Reserve the highest **5% of geometry groups** with **all their observations/materials** in `heldout_top5.csv`. This is 5% of *unique geometries*, not necessarily exactly 5% of CSV rows. Do not use this file during training, CV, validation, test, MCTS, or parameter selection.
- Split remaining 95% by geometry group into training, validation, and test. Choose surrogate by training CV and validation, refit on training+validation only. Ordinary test-set metrics exclude the 5% high-performance challenge set.
- Freeze `best_experimental_surrogate.joblib`; evaluate its prediction quality on ordinary held-out test data.
- Fix material to `rediscovery.material_id` (default 100), hold material descriptors constant, optimize only 11D geometry using revised logistic c-MCTS, hypersphere c-MCTS, and random search. All use the same 2,000 model-query budget and 30 seeds by default.
- **Only the analysis notebook** loads `heldout_top5.csv`. It calculates an RMS normalized geometry distance to withheld, experimentally high-performing designs of the same filament. The hit threshold (0.10 by default) is declared before MCTS runs. This demonstrates proximity to previously measured high performers—not an experimental measurement of proposed new geometry.
- Selected material 100 is an explicit illustrative choice. The fixed-material subproblem has a smaller withheld pool. Predeclare and justify any material choice and evaluate all compared optimizers on the same material.

## Execute (from this directory inside a PyPhysTree repository)

```bash
pip install numpy pandas pyyaml scikit-learn optuna catboost joblib matplotlib scipy pyDOE
python -u train_surrogate.py
python -u rediscovery_run.py --jobs 30
jupyter notebook rediscovery_analysis.ipynb
```

Run all notebook cells to create `rediscovery_convergence.png` and `rediscovery_table.tex`.

The MCTS runner **never imports the heldout file**. Its objective is `-surrogate.predict(x)`; the revised logistic sampler is the repository's native implementation, with `global_mix=0.5`, not an alternative regression engine. Any optimizer proposal outside training-set bounds is clipped to those bounds before surrogate evaluation; the evaluated coordinate is returned to MCTS. Its checkpoint traces are saved in a single resumable `rediscovery_results.jsonl` file.

## Caveats

- A frozen experimental-data surrogate can be exploited outside reliable predictive regions; monitor model error and validate proposed designs independently before experimental claims.
- The nearest withheld point is **not** necessarily the measured performance of the optimizer-proposed geometry. Report geometric hit rate, not prospective experimental success.
- The withheld top-5% set is formed using experimental labels once before modeling, exclusively to define a blind final challenge; changing its selection threshold after seeing optimization results would compromise validation.
- `rediscovery_run.py` must run from a directory nested in the PyPhysTree repository. It intentionally does not patch or modify core `lgtree` code.
