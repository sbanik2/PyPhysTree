import numpy as np
import random
import logging
import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import tempfile
# Import the main driver from your current lgtree repository
from lgtree.lgtree import run_optimisation_mcts 

# -------------------- Constants --------------------
EVAL_CUTOFF = 15000  # Max allowed evaluations
DIM = 4
LB = np.array([0.1, 0.1, 0.1, 0.1])
UB = np.array([2.0, 10.0, 10.0, 2.0])
NTREES = 20
ALPHA = 0.5
DROP_FACTOR = 0.7
A_MIN, A_MAX = 0.008, 0.08
EXPLORE_CONSTANT_MIN = 2e-1
TOP_K = 4

# -------------------- Objective Function --------------------

# Constants
P = 6000.0       # lb
L = 14.0         # in
E = 30e6         # psi
G = 12e6         # psi
tau_max = 13600  # psi
sigma_max = 30000  # psi
delta_max = 0.25   # in

def welded_beam_constraints(x):
    """Constraints: g(x) <= 0"""
    h, l, t, b = x

    tau_prime = P / (np.sqrt(2) * h * l)
    M = P * (L + l / 2.0)
    R = np.sqrt((l**2) / 4.0 + ((h + t) / 2.0)**2)
    J = 2.0 * np.sqrt(2) * h * l * (l**2 / 12.0 + ((h + t) / 2.0)**2)
    tau_double_prime = M * R / J
    tau = np.sqrt(tau_prime**2 + 2 * tau_prime * tau_double_prime * l / (2 * R) + tau_double_prime**2)

    # σ
    sigma = 6 * P * L / (b * t**2)

    # δ
    delta = 6 * P * L**3 / (E * b * t**3)

    # Pc (Buckling load)
    term1 = 4.013 * E * np.sqrt(t**2 * b**6 / 36.0) / L**2
    term2 = (1 - t / (2 * L) * np.sqrt(E / (4 * G)))
    P_c = term1 * term2

    # Constraints
    g = np.zeros(7)
    g[0] = tau - tau_max                 # Shear stress
    g[1] = sigma - sigma_max            # Normal stress
    g[2] = delta - delta_max            # Deflection
    g[3] = h - b                        # Geometry
    g[4] = P - P_c                      # Buckling load
    g[5] = 0.125 - h                    # Minimum weld thickness
    g[6] = (1.10471 * h**2 * l + 0.04811 * t * b * (14.0 + l)) - 5  # Stress ratio

    return g

def welded_beam_objective(x):
    """Objective: Minimize cost if feasible, else apply large penalty"""
    h, l, t, b = x
    constraints = welded_beam_constraints(x)

    if np.any(constraints > 0):
        val =  1e10  # Penalty for infeasible design
    else:
        val = 1.10471 * h**2 * l + 0.04811 * t * b * (14.0 + l)

    return val


def welded_beam_wrapper(x):
    """Return parameters unchanged and original penalized welded-beam cost."""
    score = welded_beam_objective(x)
    return list(x), score

# -------------------- Parallel independent trials --------------------
# Each worker uses an automatically cleaned private scratch directory.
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
    # Capture all objective calls and constraints in one final JSON.
    evaluations = []

    def recorded_objective(x):
        coords = np.asarray(x, dtype=float).ravel()
        updated_x, score = welded_beam_wrapper(coords)
        residuals = welded_beam_constraints(coords)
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

    with tempfile.TemporaryDirectory(prefix=f"mcts_welded_{trial_index:03d}_") as scratch:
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
                target=0.0,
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
    g_best = welded_beam_constraints(x_best)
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
        "problem": "welded_joint",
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
    ap = argparse.ArgumentParser(description="Independent parallel welded-joint MCTS trials")
    ap.add_argument("--trials", type=int, default=30,
                    help="Number of independent trials (paper: 30)")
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
        "alpha": ALPHA, "target": 0.0,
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
        print(f"BEST PARAMETERS [h, l, t, b]: {best['best_parameters']}")
    print(f"Results: {results_path}")
