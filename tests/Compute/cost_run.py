#!/usr/bin/env python3
"""Standalone F1 computational overhead profile of unified PyPhysTree c-MCTS.

Reads ONLY paper_settings.yaml; no run_all.py, Trial_functions.py, table_params.tex,
or baseline optimizer dependencies. Each measurement executes in a fresh Python
subprocess. Parent is the sole writer to cost_results.jsonl.

    python -u cost_run.py                   # sequential, response-letter timing protocol
    python -u cost_run.py --jobs 30         # parallel; NOT timing-comparable to response letter
    python -u cost_run.py --help
"""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import logging
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def repo_import_path():
    for parent in [HERE, *HERE.parents]:
        if (parent / "lgtree" / "lgtree.py").is_file() and (parent / "lgtree" / "utils.py").is_file():
            return str(parent)
    raise SystemExit("Cannot find updated PyPhysTree repository. Place compute/ under the repository (e.g. tests/compute or examples/compute).")


def settings():
    import yaml
    return yaml.safe_load((HERE / "paper_settings.yaml").read_text())


def rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


class EvaluationLimit(Exception):
    pass


class CountedObjective:
    def __init__(self, budget):
        self.budget = int(budget)
        self.calls = 0
        self.best = float("inf")
        self.first_hit = None
        self.objective_seconds = 0.0
        self.target_error = None

    def __call__(self, x):
        if self.calls >= self.budget:
            raise EvaluationLimit()
        import numpy as np
        t0 = time.perf_counter()
        value = float(np.dot(x, x))  # F1 Sphere: f(x)=sum(x_i^2)
        self.objective_seconds += time.perf_counter() - t0
        self.calls += 1
        self.best = min(self.best, value)
        if self.first_hit is None and self.target_error is not None and self.best <= self.target_error:
            self.first_hit = self.calls
        return np.asarray(x, dtype=float), value


def perform_worker(args):
    import numpy as np
    sys.path.insert(0, repo_import_path())
    from lgtree import utils as U
    from lgtree.lgtree import MCTSBatch, run_global_tree_batch, run_local_tree_batch

    cfg = settings()
    p = cfg["mcts"][args.method]
    d = args.dim
    budget = args.budget
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Fit profiling uses the LogisticRegression symbol imported by unified lgtree.utils.
    # The patch is worker-local, not a change to the installed repository files.
    fit_stats = {"count": 0, "seconds": 0.0}
    original_lr = U.LogisticRegression

    class TimedLR(original_lr):
        def fit(self, *fit_args, **fit_kwargs):
            start = time.perf_counter()
            try:
                return super().fit(*fit_args, **fit_kwargs)
            finally:
                fit_stats["count"] += 1
                fit_stats["seconds"] += time.perf_counter() - start

    U.LogisticRegression = TimedLR
    lower = np.full(d, float(cfg["problem"]["lower_bound"]))
    upper = np.full(d, float(cfg["problem"]["upper_bound"]))
    objective = CountedObjective(budget)
    objective.target_error = args.target_err
    ntrees = int(p["ntrees"])
    heads = U._latin(ntrees, lower, upper)
    configs = {
        i: dict(a=float(a), b=0.5, root_data=heads[i], head_data=None,
                lower_bounds=lower, upper_bounds=upper)
        for i, a in enumerate(np.linspace(0.008, 0.08, ntrees))
    }
    logger = logging.getLogger("cost_profile")
    logger.handlers[:] = [logging.NullHandler()]
    logger.propagate = False
    logger.setLevel(logging.CRITICAL)
    mode = "logistic" if args.method == "cMCTS" else "hypersphere"
    common = dict(objfunc=objective, logger=logger, nexpand=2, nsimulate=1,
                  nplayouts=10, verbose=False, sampling_mode=mode,
                  logistic_kwargs=(dict(cfg["logistic"]) if mode == "logistic" else None),
                  niterations=5)
    gopts = dict(common, explore_constant_min=float(p["explore_constant_min"]),
                 explore_constant_max=1e300, max_depth=12, patience=4,
                 score_threshold_iterations=2)
    lopts = dict(common, max_depth=int(1e6), patience=1,
                 score_threshold_iterations=int(1e6),
                 explore_constant_min=0.0, explore_constant_max=0.0)
    locopts = dict(stagnation_threshold=2, alpha=float(p["alpha"]),
                   target=float(cfg["problem"]["global_minimum"]),
                   aggressive_drop_factor=float(p["drop_factor"]),
                   epsilon=1e-30, n_iterations=10**9)

    rss0 = rss_mb()
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            top, total = run_global_tree_batch(MCTSBatch(config_dict=configs, **gopts),
                                               top_k=int(p["top_k"]))
            local_configs = {
                i: dict(a=r["a"], b=r["b"], root_data=r["parameter"],
                        head_data=None, lower_bounds=r["lb"], upper_bounds=r["ub"])
                for i, r in top.items()
            }
            run_local_tree_batch(MCTSBatch(config_dict=local_configs, **lopts),
                                 top, objective, logger,
                                 total_evals_sofar=total, **locopts)
        except EvaluationLimit:
            pass
    wall = time.perf_counter() - start
    if objective.calls != budget:
        raise RuntimeError(f"Incomplete run: {objective.calls} evaluations, expected {budget}")
    overhead = wall - objective.objective_seconds
    return dict(method=args.method, func="F1", dim=d, seed=args.seed,
                budget=budget, evals=objective.calls,
                wall=wall, t_obj=objective.objective_seconds,
                overhead=overhead, overhead_ms_per_eval=1e3 * overhead / budget,
                n_fits=fit_stats["count"], t_fit=fit_stats["seconds"],
                peak_rss_mb=rss_mb(), extra_rss_mb=rss_mb() - rss0,
                best_err=objective.best,
                target_err=args.target_err,
                evals_to_target=objective.first_hit,
                sampling_mode=mode, sampler_settings=(cfg["logistic"] if mode == "logistic" else None),
                mcts_settings=p, protocol="sequential" if args.jobs == 1 else "concurrent",
                # Record the *actual* jobs count from parent, not worker default.
                parallel_jobs=args.jobs)


def main():
    cfg = settings()
    ecfg = cfg["experiment"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=int(ecfg.get("jobs", 1)))
    parser.add_argument("--seeds", type=int, default=int(ecfg["seeds"]))
    parser.add_argument("--budget", type=int, default=int(ecfg["budget"]))
    parser.add_argument("--dims", nargs="+", type=int, default=ecfg["dimensions"])
    parser.add_argument("--target-err", type=float, default=float(ecfg["target_error"]))
    parser.add_argument("--out", default=ecfg["output"])
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=ecfg["methods"], help=argparse.SUPPRESS)
    parser.add_argument("--dim", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.jobs < 1 or args.seeds < 1 or args.budget < 1:
        parser.error("jobs, seeds, budget must each be positive")
    if args.worker:
        print("RESULT " + json.dumps(perform_worker(args)), flush=True)
        return
    repo_import_path()  # early error if not in PyPhysTree checkout
    output = Path(args.out).resolve()
    done = set()
    if output.exists():
        with output.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if (r.get("budget") == args.budget
                        and r.get("target_err") == args.target_err
                        and r.get("parallel_jobs") == args.jobs
                        and r.get("protocol") == ("sequential" if args.jobs == 1 else "concurrent")):
                    done.add((r.get("method"), r.get("dim"), r.get("seed")))
    tasks = [(method, dim, seed)
             for dim in args.dims for method in ecfg["methods"] for seed in range(args.seeds)
             if (method, dim, seed) not in done]
    print(f"F1 cost profile: {len(tasks)} pending / {len(args.dims)*len(ecfg['methods'])*args.seeds} total; concurrent jobs={args.jobs}", flush=True)

    def execute(t):
        method, dim, seed = t
        cmd = [sys.executable, str(HERE / "cost_run.py"), "--worker", "--method", method,
               "--dim", str(dim), "--seed", str(seed), "--budget", str(args.budget),
               "--target-err", str(args.target_err), "--jobs", str(args.jobs)]
        p = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
        hits = [s[len("RESULT "):] for s in p.stdout.splitlines() if s.startswith("RESULT ")]
        if p.returncode or len(hits) != 1:
            return t, None, (p.stderr or p.stdout)[-3000:]
        return t, json.loads(hits[0]), None

    if not tasks:
        return
    # Only the parent process writes results; safe with --jobs > 1.
    errors = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, output.open("a") as out:
        futs = [pool.submit(execute, x) for x in tasks]
        for index, fut in enumerate(as_completed(futs), 1):
            t, record, err = fut.result()
            if err:
                errors += 1
                print(f"[{index}/{len(tasks)}] FAIL {t}: {err}", flush=True)
            else:
                out.write(json.dumps(record, allow_nan=False) + "\n")
                out.flush()
                print(f"[{index}/{len(tasks)}] DONE {t}", flush=True)
    if errors:
        raise SystemExit(f"{errors} runs failed; successful runs remain in {output.name}")
    print(f"Completed. Results: {output}")


if __name__ == "__main__":
    main()
