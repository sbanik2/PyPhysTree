import numpy as np
import random
import logging
import math
import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import tempfile
# Import the main driver from your current lgtree repository
from lgtree.lgtree import run_optimisation_mcts 
from itertools import product

# -------------------- Constants --------------------
EVAL_CUTOFF = 15000  # Max allowed evaluations (total across all trees)
DIM = 4
# [T_s, T_h, R, L] (Shell Thickness, Head Thickness, Inner Radius, Cylinder Length)
# Note: Bounds from the paper (Figure 6) often treat these as discrete or continuous.
# We use continuous float bounds here.
LB = np.array([0.0, 0.0, 10.0, 10.0], dtype=float)    # Lower bounds
UB = np.array([99.0, 99.0, 200.0, 200.0], dtype=float)  # Upper bounds

# Optimization Hyperparameters for MCTS
NTREES = 20          # Number of global search trees
ALPHA = 0.08         # Exponent for adaptive window scaling in local search
DROP_FACTOR = 0.98   # Aggressive decay factor for non-improving steps
A_MIN, A_MAX = 0.008, 0.08 # Range for depth-scaling parameter 'a'
EXPLORE_CONSTANT_MIN = 5e-1 # Minimum UCB constant for exploitation
TOP_K = 4            # Number of best global trees to promote to local search

# -------------------- Objective Function --------------------

# Constants
pi = np.pi


def pressure_vessel_constraints(x):
    """Constraints: g_i(x) <= 0"""
    x1, x2, x3, x4 = x  # [T_s, T_h, R, L]

    g = np.zeros(4)
    g[0] = -x1 + 0.0193 * x3                                  # g1(x)
    g[1] = -x2 + 0.00954 * x3                                 # g2(x)
    g[2] = -pi * x3**2 * x4 - (4.0 / 3.0) * pi * x3**3 + 1296000  # g3(x)
    g[3] = x4 - 240                                           # g4(x)

    return g

def pressure_vessel_objective(x):
    """Objective: Minimize cost if feasible, else apply large penalty"""
    x1, x2, x3, x4 = x  # [T_s, T_h, R, L]
    constraints = pressure_vessel_constraints(x)

    # Penalize if any constraint or bound is violated
    if np.any(constraints > 0) or np.any(x < LB) or np.any(x > UB):
        val = 1e10
    else:
        val = (
            0.6224 * x1 * x3 * x4 +
            1.7781 * x2 * x3**2 +
            3.1661 * x1**2 * x4 +
            19.84 * x1**2 * x3
        )

    return val


def pressure_vessel_wrapper(x):
    """
    Adapter function for the MCTS framework.
    MCTS requires objective functions to return (relaxed_parameters, score).
    Since this problem is analytic and doesn't involve local relaxation (like LAMMPS),
    we return the input parameters 'x' unchanged.
    """
    score = pressure_vessel_objective(x)
    return list(x), score

# -------------------- Parallel independent trials --------------------
# Each worker has a private working directory because the objective writes
# dumpfile.dat, and the MCTS implementation may also write working files.
LOGISTIC_SETTINGS = {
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
    "adapt_mix": False,
    "window": 0,
    "unit_steps": False,
}


def run_trial(trial_index, seed):
    # MCTS implementations can create scratch files. Isolate each worker in
    # an automatically cleaned temporary directory; do NOT create trials/.
    random.seed(seed)
    np.random.seed(seed)
    print(f"TRIAL {trial_index}: start, seed={seed}", flush=True)
    # Capture every objective call, in exact execution order, for this trial.
    # Unlike dumpfile.dat, this also records the evaluated constraints and feasibility.
    evaluations = []

    def recorded_objective(x):
        coords = np.asarray(x, dtype=float).ravel()
        updated_x, score = pressure_vessel_wrapper(coords)
        residuals = pressure_vessel_constraints(coords)
        feasible = bool(np.all(np.isfinite(coords))
                        and np.all(coords >= LB) and np.all(coords <= UB)
                        and np.all(residuals <= 0) and np.isfinite(score)
                        and score < 1e10)
        evaluations.append({
            "eval": len(evaluations) + 1,
            "parameters": coords.tolist(),
            "score": float(score),
            "feasible": feasible,
            "constraints": residuals.tolist(),
        })
        return updated_x, score

    with tempfile.TemporaryDirectory(prefix=f"mcts_pressure_{trial_index:03d}_") as scratch:
        original_cwd = Path.cwd()
        try:
            os.chdir(scratch)
            logger = logging.getLogger(f"MCTS_trial_{trial_index}")
            logger.handlers.clear()
            logger.addHandler(logging.NullHandler())
            logger.propagate = False
            minscore, best_parameter = run_optimisation_mcts(
                objfunc=recorded_objective,
                logger=logger,
                lb=LB,
                ub=UB,
                ntrees=NTREES,
                top_k=TOP_K,
                a_min=A_MIN,
                a_max=A_MAX,
                b0=0.5,
                explore_constant_min=EXPLORE_CONSTANT_MIN,
                n_total_evals=EVAL_CUTOFF,
                alpha=ALPHA,
                target=5000.0,
                aggressive_drop_factor=DROP_FACTOR,
                sampling_mode="logistic",
                logistic_kwargs=LOGISTIC_SETTINGS,
                verbose=True,
            )
        finally:
            os.chdir(original_cwd)

    x_best = np.asarray(best_parameter, dtype=float).ravel()
    if x_best.shape != (DIM,):
        raise RuntimeError(f"Trial {trial_index}: wrong parameter shape: {x_best.shape}")
    g_best = pressure_vessel_constraints(x_best)
    feasible = bool(np.isfinite(x_best).all() and np.isfinite(minscore)
                    and np.all(x_best >= LB) and np.all(x_best <= UB)
                    and np.all(g_best <= 0) and float(minscore) < 1e10)
    return {
        "trial": trial_index,
        "seed": int(seed),
        "best_score": float(minscore),
        "best_parameters": x_best.tolist(),
        "constraints": g_best.tolist(),
        "feasible": feasible,
        "n_evaluations_recorded": len(evaluations),
        "evaluations": evaluations,
    }


def write_results(path, trials, n_requested, settings, workers):
    ordered = sorted(trials, key=lambda r: r["trial"])
    feasible = [r for r in ordered if r["feasible"]]
    best = min(feasible, key=lambda r: r["best_score"]) if feasible else None
    payload = {
        "problem": "pressure_vessel",
        "n_trials_requested": n_requested,
        "n_trials_completed": len(ordered),
        "parallel_workers": workers,
        "settings": settings,
        "trials": ordered,
        "best_overall": best,
    }
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temp, path)
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Independent parallel pressure-vessel MCTS trials")
    ap.add_argument("--trials", type=int, default=13,
                    help="Number of independent trials (paper: 13)")
    ap.add_argument("--workers", type=int, default=None,
                    help="Parallel trials (default: min(trials, CPU count))")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="Base seed for reproducible trials")
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials must be >= 1")
    workers = min(args.trials, os.cpu_count() or 1) if args.workers is None else args.workers
    if workers < 1:
        ap.error("--workers must be >= 1")
    workers = min(workers, args.trials)
    root = Path.cwd().resolve()
    results_path = root / "trial_results.json"
    if results_path.exists():
        ap.error("trial_results.json already exists. Preserve or move previous results before a new run.")

    seeds = ([(args.seed_base + i) % (2**32) for i in range(args.trials)]
             if args.seed_base is not None else
             [random.SystemRandom().randint(1, 2**32 - 1) for _ in range(args.trials)])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Trial seeds must be distinct")

    settings = {
        "dimension": DIM, "lower_bounds": LB.tolist(), "upper_bounds": UB.tolist(),
        "n_total_evals": EVAL_CUTOFF, "ntrees": NTREES, "top_k": TOP_K,
        "a_min": A_MIN, "a_max": A_MAX, "b0": 0.5,
        "explore_constant_min": EXPLORE_CONSTANT_MIN,
        "alpha": ALPHA, "target": 5000.0,
        "aggressive_drop_factor": DROP_FACTOR,
        "sampling_mode": "logistic", "logistic_kwargs": LOGISTIC_SETTINGS,
    }
    print(f"Running {args.trials} independent trials with {workers} concurrent workers", flush=True)
    print("All objective evaluations and trial summaries go to trial_results.json; scratch files are discarded.", flush=True)
    trials = []
    # spawn avoids inheriting live MCTS state (and file handles) from parent.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_trial, i, seed): i
                   for i, seed in enumerate(seeds, 1)}
        try:
            for future in as_completed(futures):
                trial = future.result()
                trials.append(trial)
                best = write_results(results_path, trials, args.trials, settings, workers)
                print(f"TRIAL {trial['trial']} finished: score={trial['best_score']:.6f}, "
                      f"feasible={trial['feasible']} ({len(trials)}/{args.trials})", flush=True)
        except BaseException:
            if trials:
                write_results(results_path, trials, args.trials, settings, workers)
            raise

    if best is None:
        print("No feasible solution found")
    else:
        print(f"BEST TRIAL: {best['trial']}; SEED: {best['seed']}")
        print(f"BEST COST: {best['best_score']:.9f}")
        print(f"BEST PARAMETERS [T_s, T_h, R, L]: {best['best_parameters']}")
    print(f"Results: {results_path}")
