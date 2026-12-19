#!/usr/bin/env python3
"""All optimizer calls. These wrappers directly import PyPhysTree; no monkey-patching.
The revised logistic implementation must be installed at lgtree/utils.py.
"""
import io, contextlib, logging, random
import numpy as np
from lgtree import utils as U
from lgtree.lgtree import MCTSBatch, run_global_tree_batch, run_local_tree_batch

class BudgetExceeded(Exception): pass

class Counted:
    """Objective wrapper: hard evaluation cap + best-so-far trace.  MCTS API: x -> (x, value)."""
    def __init__(self, f, budget):
        self.f, self.budget, self.n, self.best, self.trace = f, budget, 0, np.inf, np.empty(budget)
    def __call__(self, x):
        if self.n >= self.budget: raise BudgetExceeded
        x = np.asarray(x, float); v = float(self.f(x))
        self.best = min(self.best, v); self.trace[self.n] = self.best; self.n += 1
        return x, v


def run_cmcts(fobj, lb, ub, cfg, seed, sampling, p, sampler_kwargs=None, mcts_cfg=None):
    """p = dict(ntrees, top_k, alpha, drop_factor, explore_constant_min); the known optimum cfg['global_min_value'] is the numerical target guard."""
    random.seed(seed); np.random.seed(seed)
    logger = logging.getLogger("run_all"); logger.handlers[:] = [logging.NullHandler()]; logger.propagate = False; logger.setLevel(logging.CRITICAL)
    ntrees, top_k = int(p["ntrees"]), int(p["top_k"]); alpha, drop, ec_min = float(p["alpha"]), float(p["drop_factor"]), float(p["explore_constant_min"])
    m = dict(mcts_cfg or {})
    target = float(cfg.get("global_min_value", 0.0) or 0.0)
    a_min, a_max, b0 = float(m.get("a_min", .008)), float(m.get("a_max", .08)), float(m.get("b0", .5))
    heads = U._latin(ntrees, lb, ub)
    conf = {i: dict(a=float(a), b=b0, root_data=heads[i], head_data=None, lower_bounds=lb, upper_bounds=ub) for i, a in enumerate(np.linspace(a_min, a_max, ntrees))}
    common = dict(objfunc=fobj, logger=logger, nexpand=int(m.get("nexpand", 2)), nsimulate=int(m.get("nsimulate", 1)), nplayouts=int(m.get("nplayouts", 10)), verbose=False, sampling_mode=sampling, logistic_kwargs=(sampler_kwargs if sampling == "logistic" else None), niterations=int(m.get("niterations", 5)))
    gkw = dict(common, explore_constant_min=ec_min, explore_constant_max=1e300, max_depth=int(m.get("max_depth_global", 12)), patience=int(m.get("patience_global", 4)), score_threshold_iterations=int(m.get("score_threshold_global", 2)))
    lkw = dict(common, max_depth=int(1e6), patience=int(m.get("patience_local", 1)), score_threshold_iterations=int(1e6), explore_constant_min=0.0, explore_constant_max=0.0)
    loc = dict(stagnation_threshold=int(m.get("stagnation_threshold", 2)), alpha=alpha, target=target, aggressive_drop_factor=drop, epsilon=float(m.get("epsilon", 1e-30)), n_iterations=10**9)
    try:
        top, tot = run_global_tree_batch(MCTSBatch(config_dict=conf, **gkw), top_k=top_k)
        lconf = {i: dict(a=r["a"], b=r["b"], root_data=r["parameter"], head_data=None, lower_bounds=r["lb"], upper_bounds=r["ub"]) for i, r in top.items()}
        run_local_tree_batch(MCTSBatch(config_dict=lconf, **lkw), top, fobj, logger, total_evals_sofar=tot, **loc)
    except BudgetExceeded:
        pass



def run_nevergrad(obj, lb, ub, seed, name, num_workers=1):
    import nevergrad as ng
    d = len(lb); param = ng.p.Array(shape=(d,), lower=lb, upper=ub); param.random_state.seed(seed)
    param.value = lb + np.random.default_rng(seed).random(d) * (ub - lb)                # random start inside the box
    opt = ng.optimizers.registry[name](parametrization=param, budget=obj.budget, num_workers=num_workers)
    for _ in range(obj.budget):
        x = opt.ask(); opt.tell(x, obj(np.asarray(x.value))[1])

def run_pyswarms(obj, lb, ub, seed, n=30, c1=1.49618, c2=1.49618, w=0.7298):
    """global-best PSO of the pyswarms package, Clerc constriction coefficients, 30 particles"""
    from pyswarms.single.global_best import GlobalBestPSO
    np.random.seed(seed)
    GlobalBestPSO(n_particles=n, dimensions=len(lb), options=dict(c1=c1, c2=c2, w=w), bounds=(lb, ub)).optimize(
        lambda X: np.array([obj(x)[1] for x in X]), iters=10**9, verbose=False)

def run_woa(obj, lb, ub, seed, n=30, b=1.0, a_initial=2.0, a_final=0.0):
    """Whale Optimization Algorithm (Mirjalili & Lewis 2016), 30 whales, 'a' decreases 2 -> 0 over the whole budget"""
    rng = np.random.default_rng(seed); d = len(lb); T = max(1, obj.budget // n)
    X = lb + rng.random((n, d)) * (ub - lb); F = np.array([obj(x)[1] for x in X]); k = F.argmin(); best, bf = X[k].copy(), F[k]
    for t in range(T):
        a = a_initial + (a_final - a_initial) * (t / T); a2 = -1.0 + t * (-1.0 / T)
        for i in range(n):
            r1, r2 = rng.random(), rng.random(); A_ = 2 * a * r1 - a; C = 2 * r2
            p, l = rng.random(), (a2 - 1) * rng.random() + 1
            if p < 0.5:
                if abs(A_) >= 1: Xr = X[rng.integers(n)]; X[i] = Xr - A_ * np.abs(C * Xr - X[i])
                else:            X[i] = best - A_ * np.abs(C * best - X[i])
            else:                X[i] = np.abs(best - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + best
            X[i] = np.clip(X[i], lb, ub); F[i] = obj(X[i])[1]
            if F[i] < bf: bf, best = F[i], X[i].copy()




def run_optimizer(method, counted, lb, ub, function_cfg, seed, tree_params, logistic_params, baseline_params, mcts_params):
    if method in {"cMCTS", "cMCTS_fixed"}:
        return run_cmcts(counted, lb, ub, function_cfg, seed, "logistic", tree_params,
                         sampler_kwargs=logistic_params, mcts_cfg=mcts_params)
    if method in {"cMCTS_hypersphere", "cMCTS_hypersphere_fixed"}:
        return run_cmcts(counted, lb, ub, function_cfg, seed, "hypersphere", tree_params,
                         sampler_kwargs=None, mcts_cfg=mcts_params)
    if method == "WOA":
        p=baseline_params[method]
        return run_woa(counted, lb, ub, seed, n=int(p["population"]), b=float(p["spiral_b"]),
                       a_initial=float(p["a_initial"]), a_final=float(p["a_final"]))
    if method == "PSO_pyswarms":
        p=baseline_params[method]
        return run_pyswarms(counted, lb, ub, seed, n=int(p["particles"]),
                            c1=float(p["c1"]), c2=float(p["c2"]), w=float(p["w"]))
    if method in baseline_params:
        p=baseline_params[method]
        return run_nevergrad(counted, lb, ub, seed, p["optimizer"], num_workers=int(p["num_workers"]))
    raise ValueError("Unknown optimizer: " + method)
