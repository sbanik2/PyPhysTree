#!/usr/bin/env python
"""Run the analytical benchmark suite and write all results to one JSONL file.

Run from examples/01_High_Dim_Benchmarks (or repository root).
The runner imports the repository lgtree classes directly; NO monkey-patching.
Results are one JSON object per (method, function, seed, budget, configuration).
Use --status and rerun the same command to resume; --jobs controls processes.
A hard cap is imposed on evaluator calls. Some optimizers may STOP BEFORE the cap;
such records are marked incomplete and are not treated as full-budget observations.
"""
import os, sys, io, json, time, random, logging, argparse, contextlib, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                                   # one BLAS thread per worker
import numpy as np, yaml
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, HERE)           # repo root -> lgtree ; this folder -> Trial_functions
import matplotlib; matplotlib.use("Agg")
try:
    import pyDOE
except ImportError:
    import pydoe, sys as _s; _s.modules["pyDOE"] = pydoe
from optimizers import Counted, BudgetExceeded, run_optimizer
import Trial_functions as TF

PAPER = yaml.safe_load(open(os.path.join(HERE, "paper_settings.yaml")))
COMMON = PAPER["common"]
CFG = PAPER["functions"]
LOGISTIC = PAPER["logistic"]
BASELINE_CONFIGS = PAPER["baselines"]
MCTS_CONFIG = COMMON["mcts"]
TREE_SETTINGS = PAPER["selected_tree_settings"]                                  # CFG: F1..F23 -> per-function parameters
RAW = {k: getattr(v, "__wrapped__", v) for k, v in TF.FUNCTIONS.items()}   # bypass the dumpfile.dat logging
CANON_OPT = {"F1": 0.0, "F5": 1.0, "F9": 0.0, "F10": 0.0, "F11": 0.0}      # optimum location (native coordinates) of the shiftable functions
SHIFTABLE = ["F1", "F5", "F9", "F10", "F11"]

NG = {k: v for k,v in BASELINE_CONFIGS.items() if k not in ("WOA", "PSO_pyswarms")}
# The 4 tree methods are disjoint rows in ONE file (not post-hoc replaced runs).
CMCTS = {"cMCTS": ("logistic", False), "cMCTS_hypersphere": ("hypersphere", False),
         "cMCTS_fixed": ("logistic", True), "cMCTS_hypersphere_fixed": ("hypersphere", True)}
METHODS = ["cMCTS", "cMCTS_hypersphere", "cMCTS_fixed", "cMCTS_hypersphere_fixed",
           "WOA", "PSO_pyswarms", "CMA", "DE", "OnePlusOne", "Powell", "RandomSearch", "ChainCMAPowell"]
MAIN_FUNCS = [f"F{i}" for i in range(1, 24)]
SHIFTED = [f"{b}_{s}" for b in SHIFTABLE for s in ("S", "R", "SR") if f"{b}_{s}" not in ("F1_R", "F1_SR")]
def funcs_for(method): return MAIN_FUNCS if method.endswith("_fixed") else MAIN_FUNCS + SHIFTED



def make_problem(fid):
    """'F9' original; 'F9_S' shifted; 'F9_R' rotated about the optimum; 'F9_SR' shifted + rotated (shift and rotation fixed by common.instance_seed)."""
    base, _, suf = fid.partition("_"); shift, rot = "S" in suf, "R" in suf
    cfg = dict(CFG[base]); d = int(cfg["dim"]); lb, ub = np.full(d, float(cfg["lb"])), np.full(d, float(cfg["ub"])); f = RAW[base]
    if shift or rot:
        rng = np.random.default_rng(int(COMMON["instance_seed"]) + int(base[1:])); span = ub - lb
        o = lb + 0.2 * span + 0.6 * span * rng.random(d)
        o = np.where(np.abs(o - (lb + ub) / 2) < 0.1 * span, o + 0.25 * span, o)          # keep the optimum clear of the box centre
        Q, _ = np.linalg.qr(rng.normal(size=(d, d))); c = CANON_OPT[base]; f0 = f
        if rot and shift: f = lambda x, f0=f0, Q=Q, o=o, c=c: f0(Q @ (x - o) + c)
        elif shift:       f = lambda x, f0=f0, o=o, c=c: f0(x - o + c)
        else:             f = lambda x, f0=f0, Q=Q, c=c: f0(Q @ (x - c) + c)
    return f, lb, ub, cfg



# ------------------------------------------------------------------ one run
def settings_for(method, fid):
    base = fid.partition("_")[0]
    if method not in CMCTS:
        return {}, {}
    mode, fixed = CMCTS[method]
    p = dict(COMMON["fixed"] if fixed else TREE_SETTINGS["logistic" if mode == "logistic" else "hypersphere"][base])
    sampler = dict(LOGISTIC) if mode == "logistic" else {}
    return p, sampler


def config_hash(method, fid, p, sampler, budget, trace_every):
    cfg = dict(method=method, fid=fid, tree=p, sampler=sampler, budget=budget,
               trace_every=trace_every, instance_seed=COMMON["instance_seed"], baselines=BASELINE_CONFIGS.get(method, {}),
               mcts=MCTS_CONFIG if method in CMCTS else {}, protocol="uniform-logistic-2026-v2")
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def task(t):
    method, fid, seed, budget, p, sampler, cid = t
    random.seed(seed); np.random.seed(seed)  # also seed noisy benchmark F7 for all baseline methods
    f, lb, ub, cfg = make_problem(fid); obj = Counted(f, budget); t0 = time.perf_counter(); err = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run_optimizer(method, obj, lb, ub, cfg, seed, p, sampler,
                          BASELINE_CONFIGS, MCTS_CONFIG)
    except BudgetExceeded: pass
    except Exception as e: err = f"{type(e).__name__}: {e}"[:200]
    te = int(COMMON["trace_every"]); n = obj.n
    trace = [float(f"{obj.trace[c - 1]:.8g}") for c in range(te, n + 1, te)] if n else []
    # Do not silently extend an early-terminated run to the full budget.
    if n and (n % te): trace.append(float(f"{obj.trace[n-1]:.8g}"))     # best-so-far (flat after the run ended)
    return dict(method=method, fid=fid, seed=seed, budget=budget, evals=n, best=float(obj.best) if n else None,
                fstar=float(cfg.get("global_min_value", 0.0) or 0.0), wall=round(time.perf_counter() - t0, 3), error=err, trace=trace,
                complete=(n == budget and err is None), config_id=cid,
                tree_params=p, sampler_params=sampler, trace_every=te, baseline_params=BASELINE_CONFIGS.get(method, {}),
                mcts_params=MCTS_CONFIG if method in CMCTS else {}, protocol="uniform-logistic-2026-v2")


# ------------------------------------------------------------------ resumable results file
def read_rows(path):
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try: r = json.loads(l)
            except ValueError: continue                                  # half-written last line of a killed run
            if all(k in r for k in ("method", "fid", "seed", "budget")): rows.append(r)
    return rows

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--funcs", nargs="+", help="F1 F2 ... or transformed F9_S etc")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--seeds", type=int, default=COMMON["seeds"])
    ap.add_argument("--budget", type=int, default=COMMON["budget"])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--include-shifted", action="store_true",
                    help="Include transformed F1/F5/F9/F10/F11 cases for non-fixed methods")
    a = ap.parse_args()
    if a.budget < 1 or a.seeds < 1 or a.jobs < 1: ap.error("budget, seeds and jobs must be positive")
    requested = set(a.funcs or MAIN_FUNCS + (SHIFTED if a.include_shifted else []))
    unknown = requested - set(MAIN_FUNCS + SHIFTED)
    if unknown: ap.error(f"Unknown benchmark functions: {sorted(unknown)}")
    if a.funcs and any(x in SHIFTED for x in requested): a.include_shifted = True
    tasks = []
    for s in range(a.seeds):
        for m in a.methods:
            for f in funcs_for(m):
                if f not in requested or (f in SHIFTED and not a.include_shifted): continue
                p, sampler = settings_for(m, f)
                cid = config_hash(m, f, p, sampler, a.budget, COMMON["trace_every"])
                tasks.append((m, f, s, a.budget, p, sampler, cid))
    # Guard against divergent logistic configurations across benchmark transformations.
    assert float(LOGISTIC["global_mix"]) == 0.5, "All logistic runs require global_mix=0.5"
    existing = read_rows(a.out)
    done = {(r["method"], r["fid"], r["seed"], r["budget"], r.get("config_id"))
            for r in existing if r.get("error") is None and r.get("complete") is True}
    remaining = [t for t in tasks if (t[0], t[1], t[2], t[3], t[6]) not in done]
    print(f"{len(tasks)} requested | {len(tasks)-len(remaining)} completed | "
          f"{len(remaining)} remaining | {a.out} | {a.jobs} processes", flush=True)
    if a.status or not remaining: return
    if os.path.exists(a.out) and os.path.getsize(a.out):
        with open(a.out, "rb+") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n": fh.write(b"\n")
    t0 = time.time()
    with Pool(a.jobs) as pool, open(a.out, "a") as out:
        for i, r in enumerate(pool.imap_unordered(task, remaining, chunksize=1), 1):
            out.write(json.dumps(r, allow_nan=False) + "\n"); out.flush()
            if i % 20 == 0 or i == len(remaining):
                print(f"[{i}/{len(remaining)}] {time.time()-t0:.0f}s; "
                      f"latest {r['method']} {r['fid']} seed {r['seed']} "
                      f"evals {r['evals']}/{r['budget']} error={r['error']}", flush=True)

if __name__ == "__main__":
    main()
