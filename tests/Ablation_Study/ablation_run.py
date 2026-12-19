#!/usr/bin/env python
"""Self-contained PyPhysTree F1-F23 component-ablation experiment.

12 variants (logistic/hypersphere each with five removals), 30 seeds, 20000
objective calls per run by default. Uses the revised unified sampler in
lgtree/utils.py (NO monkeypatching). Reads ablation_settings.yaml.
Writes one resumable ablation_results.jsonl.
"""
import os, sys, io, re, json, time, random, argparse, logging, contextlib, collections
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                      # one BLAS thread per worker
import numpy as np, yaml
import warnings; warnings.filterwarnings("ignore")
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
# Find repository root regardless of examples/ or tests/ directory placement.
from pathlib import Path
REPO_ROOT = next((p for p in Path(HERE).resolve().parents if (p / "lgtree" / "MCTS.py").exists()), None)
if REPO_ROOT is None:
    raise RuntimeError("Place the ablation directory inside PyPhysTree, which contains lgtree/")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, HERE)

try:
    import pyDOE                                        # repo imports `pyDOE`; newer installs call it `pydoe`
except ImportError:
    import pydoe, sys as _s; _s.modules["pyDOE"] = pydoe
from lgtree import utils as U
from lgtree.lgtree import MCTSBatch, run_global_tree_batch, run_local_tree_batch
# Benchmark functions defined inline below; no external Trial_functions.py needed.
# ------------------------------------------------------------------ Inline original benchmark definitions
#!/usr/bin/env python
# coding: utf-8

import numpy as np
import functools

# -------------------- Logging Decorator --------------------
def log_execution(func):
    """
    Decorator that executes the function, then writes the
    input 'x' and output 'value' to 'dumpfile.dat'.
    Format: x1,x2,...,xn | value
    """
    @functools.wraps(func)
    def wrapper(x):
        # 1. Execute the actual mathematical function
        # CORRECTION: The defined functions return a scalar 'value', not a tuple.
        # We capture the value here and pair it with x manually.
        result_val = func(x)
        result_x = x

        # 2. Prepare data for logging
        # Ensure x is flat and converted to string
        if hasattr(result_x, "flatten"):
            x_flat = result_x.flatten()
        elif isinstance(result_x, list):
            x_flat = np.array(result_x).flatten()
        else:
            x_flat = np.array([result_x])
            
        x_str = ",".join(map(str, x_flat))

        # 3. Write to dumpfile.dat
        with open("dumpfile.dat", "a") as f:
            f.write(f"{x_str} | {result_val}\n")

        # 4. Return the result as a tuple so MCTS/Plotter keeps working
        return result_x, result_val
    return wrapper


# -------------------- Plotting helper (optional) --------------------
def plot_3d_function(func, lb, ub, resolution=100):
    """
    Plot a 2D function as a 3D surface.

    Assumes `func(x)` returns (x, f(x)).
    `lb`, `ub` are 1D arrays of lower/upper bounds.
    """
    x = np.linspace(lb[0], ub[0], resolution)
    y = np.linspace(lb[1], ub[1], resolution)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)

    for i in range(resolution):
        for j in range(resolution):
            # The decorator ensures this returns a tuple (x, val)
            _, Z[i, j] = func(np.array([X[i, j], Y[i, j]]))

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="k")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("f(x)")
    plt.tight_layout()
    plt.show()


# ====================================================================
# F1 – F23 benchmark functions
# ====================================================================

@log_execution
def sphere(x):
    """
    F1 – Sphere Function
    f(x) = sum(x_i^2)
    - Bounds: [-100, 100]
    - Dimension: any (here: 2 for plotting)
    - Global Minimum: f(x) = 0 at x = 0
    """
    value = np.sum(x**2)
    return value


@log_execution
def schwefel_2_22(x):
    """
    F2 – Schwefel 2.22 Function
    f(x) = sum(|x_i|) + prod(|x_i|)
    - Bounds: [-10, 10]
    - Global Minimum: f(x) = 0 at x = 0
    """
    x = np.asarray(x)
    value = np.sum(np.abs(x)) + np.prod(np.abs(x))
    return value


@log_execution
def schwefel_1_2(x):
    """
    F3 – Schwefel 1.2 Function
    f(x) = sum_{i=1}^{n} (sum_{j=1}^{i} x_j)^2
    - Bounds: [-100, 100]
    - Global Minimum: f(x) = 0 at x = 0
    """
    value = np.sum([np.sum(x[:i + 1]) ** 2 for i in range(len(x))])
    return value


@log_execution
def max_value(x):
    """
    F4 – Maximum Value Function
    f(x) = max(|x_i|)
    - Bounds: [-100, 100]
    - Global Minimum: f(x) = 0 at x = 0
    """
    value = np.max(np.abs(x))
    return value


@log_execution
def rosenbrock(x):
    """
    F5 – Rosenbrock Function
    f(x) = sum(100*(x_{i+1} - x_i^2)^2 + (x_i - 1)^2)
    - Bounds: [-30, 30]
    - Global Minimum: f(x) = 0 at x = [1, 1, ..., 1]
    """
    value = np.sum([100*(x[i+1] - x[i]**2)**2 + (x[i] - 1)**2 for i in range(len(x) - 1)])
    return value


@log_execution
def step_function(x):
    """
    F6 – Step Function
    f(x) = sum(floor(x_i + 0.5)^2)
    - Bounds: [-100, 100]
    - Global Minimum: f(x) = 0 at x = ( -0.5 ≤ x_i < 0.5 ) (or at x_i = 0 in the alternative form)
    """
    value = np.sum(np.abs(x + 0.5)**2)
    return value


@log_execution
def quartic_noise(x):
    """
    F7 – Quartic Function with Noise
    f(x) = sum(i * x_i^4) + random[0, 1)
    - Bounds: [-1.28, 1.28]
    - Global Minimum: f(x) ≈ 0 at x = 0
    """
    x = np.asarray(x)  # Handle lists/arrays
    indices = np.arange(1, len(x) + 1)  # 1-based indexing
    value = np.sum(indices * x**4) + np.random.uniform(0, 1)
    return value


@log_execution
def schwefel(x):
    """
    F8 – Schwefel Function
    f(x) = sum(-x_i * sin(sqrt(|x_i|)))
    - Bounds: [-500, 500]
    - Global Minimum: f(x) ≈ -418.9829 * n at x_i = 420.9687
    """
    value = np.sum(-x * np.sin(np.sqrt(np.abs(x))))
    return value


@log_execution
def rastrigin(x):
    """
    F9 – Rastrigin Function
    f(x) = sum(x_i^2 - 10 * cos(2πx_i) + 10)
    - Bounds: [-5.12, 5.12]
    - Global Minimum: f(x) = 0 at x = 0
    """
    value = np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)
    return value


@log_execution
def ackley(x):
    """
    F10 – Ackley Function
    f(x) = -20 * exp(-0.2 * sqrt(1/n * sum(x_i^2))) 
           - exp(1/n * sum(cos(2πx_i))) + 20 + e
    - Bounds: [-32, 32]
    - Global Minimum: f(x) = 0 at x = 0
    """
    x = np.asarray(x)
    n = len(x)
    sum_sq = np.sum(x**2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    term1 = -20 * np.exp(-0.2 * np.sqrt(sum_sq / n))
    term2 = -np.exp(sum_cos / n) + np.e
    value = term1 + term2 + 20
    return value


@log_execution
def griewank(x):
    """
    F11 – Griewank Function
    f(x) = 1/4000 * sum(x_i^2) - prod(cos(x_i / sqrt(i))) + 1
    - Bounds: [-600, 600]
    - Global Minimum: f(x) = 0 at x = 0
    """
    sum_sq = np.sum(x**2)
    prod_cos = np.prod([np.cos(x[i] / np.sqrt(i + 1)) for i in range(len(x))])
    
    value = sum_sq / 4000 - prod_cos + 1
    return value


@log_execution
def penalized1(x):
    """
    F12 – Penalized Function 1
    f(x) = π/n * {10*sin²(π*y1) + sum((y_i - 1)^2 * [1 + 10sin²(π*y_{i+1})]) + (y_n - 1)^2}
           + sum(u(x_i, 10, 100, 4))
    where y_i = 1 + (x_i + 1)/4
          u(x_i, a, k, m) is a penalty function
    - Bounds: [-50, 50]
    - Global Minimum: f(x) = 0
    """
    def u(xi, a=10, k=100, m=4):
        if xi > a:
            return k * (xi - a)**m
        elif xi < -a:
            return k * (-xi - a)**m
        else:
            return 0

    y = 1 + (x + 1) / 4
    term1 = 10 * np.sin(np.pi * y[0])**2
    term2 = np.sum((y[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * y[1:])**2))
    term3 = (y[-1] - 1)**2
    penalty = np.sum([u(xi) for xi in x])
    value = (np.pi / len(x)) * (term1 + term2 + term3) + penalty
    return value


@log_execution
def penalized2(x):
    """
    F13 – Penalized Function 
    f(x) = 0.1 * [sin²(3πx_1) + sum((x_i - 1)^2 * (1 + sin²(3πx_{i+1}))) 
           + (x_n - 1)^2 * (1 + sin²(2πx_n))] + sum(u(x_i, 5, 100, 4))
    - Bounds: [-50, 50]
    - Global Minimum: f(x) = 0
    """
    def u(xi, a=5, k=100, m=4):
        if xi > a:
            return k * (xi - a)**m
        elif xi < -a:
            return k * (-xi - a)**m
        else:
            return 0

    term1 = np.sin(3 * np.pi * x[0])**2
    term2 = np.sum((x[:-1] - 1)**2 * (1 + np.sin(3 * np.pi * x[1:])**2))
    term3 = (x[-1] - 1)**2 * (1 + np.sin(2 * np.pi * x[-1])**2)
    penalty = np.sum([u(xi) for xi in x])

    value = 0.1 * (term1 + term2 + term3) + penalty
    return value


@log_execution
def shekel_foxholes(x):
    """
    F14 – Shekel’s Foxholes (De Jong’s Function No. 5)
    f(x) = [0.002 + sum_{i=1}^{25} 1 / (i + (x1 - a1_i)^6 + (x2 - a2_i)^6)]^(-1)
    - Bounds: [-65, 65]
    - Dimension: 2
    - Global Minimum: f(x) ≈ 1 at x = [-32, -32]
    """
    A = [-32., -16., 0., 16., 32.]
    a1 = np.array(A * 5)
    a2 = np.repeat(A, 5)
    val = 0
    for i in range(25):
        val += 1 / (i + 1 + (x[0] - a1[i])**6 + (x[1] - a2[i])**6)
    value = (0.002 + val)**(-1)
    return value


@log_execution
def kowalik(x):
    """
    F15 – Kowalik Function
    f(x) = sum_{i=1}^{11} [a_i - (x1(bi^2 + bi*x2)) / (bi^2 + bi*x3 + x4)]^2
    - Bounds: [-5, 5]
    - Dimension: 4
    - Global Minimum: ≈ 0.000307 at x ≈ [0.1928, 0.1908, 0.1231, 0.1358]
    """
    b = np.array([4.0, 2.0, 1.0, 1/2.0, 1/4.0,
                  1/6.0, 1/8.0, 1/10.0, 1/12.0, 1/14.0, 1/16.0])
    a = np.array([0.1957, 0.1947, 0.1735, 0.1600, 0.0844,
                  0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246])

    val = 0.0
    for i in range(11):
        bi = b[i]
        num = x[0] * (bi**2 + bi * x[1])
        denom = bi**2 + bi * x[2] + x[3]
        val += (a[i] - num / denom) ** 2

    value = val
    return value


@log_execution
def six_hump_camel(x):
    """
    F16 – Six-Hump Camel Function
    f(x) = (4 - 2.1*x_1^2 + x_1^4/3)*x_1^2 + x_1*x_2 + (4*x_2^2 - 4)*x_2^2
    - Bounds: [-5, 5]
    - Global Minimum: ≈ -1.0316 at [±0.0898, ∓0.7126]
    """
    value = (4 - 2.1 * x[0]**2 + (x[0]**4) / 3) * x[0]**2 + x[0]*x[1] + (4 * x[1]**2 - 4) * x[1]**2
    return value


@log_execution
def branin(x):
    """
    F17 – Branin Function
    f(x) = (x2 - (5.1 / (4π²)) x1² + (5 / π)x1 - 6)² + 10(1 - 1 / (8π))cos(x1) + 10
    - Bounds: [-5, 5]
    - Dimension: 2
    - Global Minimum: ≈ 0.397887 at x = [-π, 12.275], [π, 2.275], or [9.42478, 2.475]
    """
    value = (x[1] - (5.1 / (4 * np.pi**2)) * x[0]**2 + 5 * x[0] / np.pi - 6)**2 + \
            10 * (1 - 1 / (8 * np.pi)) * np.cos(x[0]) + 10

    return value


@log_execution
def goldstein_price(x):
    """
    F18 – Goldstein–Price Function
    f(x) = [1 + (x1 + x2 + 1)^2 * (19 - 14x1 + 3x1² - 14x2 + 6x1x2 + 3x2²)]
           × [30 + (2x1 - 3x2)^2 * (18 - 32x1 + 12x1² + 48x2 - 36x1x2 + 27x2²)]
    - Bounds: [-2, 2]
    - Dimension: 2
    - Global Minimum: f(x) = 3 at x = [0, -1]
    """
    a = 1 + (x[0] + x[1] + 1)**2 * (
        19 - 14 * x[0] + 3 * x[0]**2 -
        14 * x[1] + 6 * x[0] * x[1] + 3 * x[1]**2
    )
    b = 30 + (2 * x[0] - 3 * x[1])**2 * (
        18 - 32 * x[0] + 12 * x[0]**2 +
        48 * x[1] - 36 * x[0] * x[1] + 27 * x[1]**2
    )

    value = a * b
    return value


@log_execution
def hartmann_3d(x):
    """
    F19 – Hartmann 3D Function
    f(x) = -sum_{i=1}^4 α_i * exp(-sum_{j=1}^3 A_ij * (x_j - P_ij)^2)
    - Bounds: [0, 1]
    - Dimension: 3
    - Global Minimum: ≈ -3.86278 at specific x
    """
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([
        [3.0, 10, 30],
        [0.1, 10, 35],
        [3.0, 10, 30],
        [0.1, 10, 35]
    ])
    P = 1e-4 * np.array([
        [3689, 1170, 2673],
        [4699, 4387, 7470],
        [1091, 8732, 5547],
        [381, 5743, 8828]
    ])
    
    outer = 0.0
    for i in range(4):
        inner = np.sum(A[i] * (x - P[i])**2)
        outer += alpha[i] * np.exp(-inner)

    value = -outer
    return value


@log_execution
def hartmann_6d(x):
    """
    F20 – Hartmann 6D Function
    f(x) = -sum_{i=1}^4 c_i * exp(-sum_{j=1}^6 a_ij * (x_j - p_ij)^2)
     - Bounds: [0, 1]
     - Dimension: 6
     - Global Minimum: ≈ -3.32
    """
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14]
    ])
    P = 1e-4 * np.array([
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381]
    ])

    outer = 0.0
    for i in range(4):
        inner = np.sum(A[i] * (x - P[i])**2)
        outer += alpha[i] * np.exp(-inner)

    value = -outer
    return value


@log_execution
def shekel_5(x):
    """
    F21 – Shekel Function (m = 5)
    f(x) = -sum_{i=1}^5 [1 / (||x - a_i||^2 + c_i)]
    - Bounds: [0, 10]
    - Dimension: 4
    - Global Minimum: ≈ -10.1532 at x_i = 4 for all i
    """
    A = np.array([
        [4.0, 4.0, 4.0, 4.0],
        [1.0, 1.0, 1.0, 1.0],
        [8.0, 8.0, 8.0, 8.0],
        [6.0, 6.0, 6.0, 6.0],
        [3.0, 7.0, 3.0, 7.0]
    ])
    C = np.array([0.1, 0.2, 0.2, 0.4, 0.4])

    value = -np.sum([1.0 / (np.sum((x - A[i])**2) + C[i]) for i in range(5)])
    
    return value


@log_execution
def shekel_7(x):
    """
    F22 – Shekel Function (m = 7)
    f(x) = -sum_{i=1}^7 [1 / (||x - a_i||^2 + c_i)]
    - Bounds: [0, 10]
    - Dimension: 4
    - Global Minimum: ≈ -10.4038 at x_i = 4 for all i
    """
    A = np.array([
        [4.0, 4.0, 4.0, 4.0],
        [1.0, 1.0, 1.0, 1.0],
        [8.0, 8.0, 8.0, 8.0],
        [6.0, 6.0, 6.0, 6.0],
        [3.0, 7.0, 3.0, 7.0],
        [2.0, 9.0, 2.0, 9.0],
        [5.0, 5.0, 3.0, 3.0]
    ])
    C = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3])

    value = -np.sum([1.0 / (np.sum((x - A[i])**2) + C[i]) for i in range(7)])
    
    return value


@log_execution
def shekel_10(x):
    """
    F23 – Shekel Function (m = 10)
    f(x) = -sum_{i=1}^{10} [1 / (||x - a_i||^2 + c_i)]
    - Bounds: [0, 10]
    - Dimension: 4
    - Global Minimum: ≈ -10.5363 at x_i = 4 for all i
    """
    A = np.array([
        [4.0, 4.0, 4.0, 4.0],
        [1.0, 1.0, 1.0, 1.0],
        [8.0, 8.0, 8.0, 8.0],
        [6.0, 6.0, 6.0, 6.0],
        [3.0, 7.0, 3.0, 7.0],
        [2.0, 9.0, 2.0, 9.0],
        [5.0, 5.0, 3.0, 3.0],
        [8.0, 1.0, 8.0, 1.0],
        [6.0, 2.0, 6.0, 2.0],
        [7.0, 3.6, 7.0, 3.6]
    ])
    C = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5])

    value = -np.sum([1.0 / (np.sum((x - A[i])**2) + C[i]) for i in range(10)])
    return value



# ====================================================================
# Aliases and lookup table: F1..F23
# ====================================================================

F1 = sphere
F2 = schwefel_2_22
F3 = schwefel_1_2
F4 = max_value
F5 = rosenbrock
F6 = step_function
F7 = quartic_noise
F8 = schwefel
F9 = rastrigin
F10 = ackley
F11 = griewank
F12 = penalized1
F13 = penalized2
F14 = shekel_foxholes
F15 = kowalik
F16 = six_hump_camel
F17 = branin
F18 = goldstein_price
F19 = hartmann_3d
F20 = hartmann_6d
F21 = shekel_5
F22 = shekel_7
F23 = shekel_10

FUNCTIONS = {
    "F1": F1,
    "F2": F2,
    "F3": F3,
    "F4": F4,
    "F5": F5,
    "F6": F6,
    "F7": F7,
    "F8": F8,
    "F9": F9,
    "F10": F10,
    "F11": F11,
    "F12": F12,
    "F13": F13,
    "F14": F14,
    "F15": F15,
    "F16": F16,
    "F17": F17,
    "F18": F18,
    "F19": F19,
    "F20": F20, 
    "F21": F21,
    "F22": F22,
    "F23": F23,
}


def get_benchmark(name: str):
    """
    Return benchmark function by ID, e.g. get_benchmark("F7").

    Each function has signature: f(x) -> (x, value).
    """
    return FUNCTIONS[name]
# ------------------------------------------------------------------ Ablation setup
CFG = yaml.safe_load(open(os.path.join(HERE, "ablation_settings.yaml")))
RAW = {k: getattr(v, "__wrapped__", v) for k, v in FUNCTIONS.items()}
CANON_OPT = {"F1": 0.0, "F5": 1.0, "F9": 0.0, "F10": 0.0, "F11": 0.0}      # optimum location in native coords (shifted/rotated versions)

# ------------------------------------------------------------------ categories (as in the paper, Table 1)
CATEGORY = {**{f"F{i}": "unimodal" for i in range(1, 8)},
            **{f"F{i}": "multimodal" for i in range(8, 14)},
            **{f"F{i}": "fixed" for i in range(14, 24)}}
ALL_FUNCS = [f"F{i}" for i in range(1, 24)]

# ------------------------------------------------------------------ variants
BASE = dict(sampling="logistic", depth_scaling=True, phases="global+local", init="lhs",
            adaptive_b=True, ntrees=None, top_k=None)
COMPONENTS = {                                           # name -> (label, overrides)
    "base":          ("base method", {}),
    "no_depthscale": ("- depth window scaling (a=0)", dict(depth_scaling=False)),
    "no_adaptive_b": ("- adaptive window b (frozen)", dict(adaptive_b=False)),
    "no_lhs":        ("- Latin hypercube roots (uniform random roots)", dict(init="uniform")),
    "one_tree":      ("- population of trees (1 global + 1 local tree)", dict(ntrees=1, top_k=1)),
    "global_only":   ("- local phase (global only)", dict(phases="global_only")),
}
FAMILIES = {"logistic": "logistic surrogate", "hypersphere": "hypersphere"}
VARIANTS = {}                                            # key -> (label, overrides on BASE)
for _fam, _fl in FAMILIES.items():
    for _c, (_cl, _ov) in COMPONENTS.items():
        VARIANTS[_fam if _c == "base" else f"{_fam}_{_c}"] = (
            f"{_fl}: {_cl}", dict(_ov, sampling=_fam))
ABLATION = list(VARIANTS)

# names used in earlier result files -> current names (applied whenever a results file is read)
ALIASES = {"full": "logistic", "no_logistic": "hypersphere", "no_depthscale": "logistic_no_depthscale",
           "no_adaptive_b": "logistic_no_adaptive_b", "no_lhs": "logistic_no_lhs",
           "one_tree": "logistic_one_tree", "global_only": "logistic_global_only"}

PRESETS = {
    "quick": dict(funcs=["F1", "F9"], seeds=2, budget=200, variants=["logistic", "hypersphere"]),
    "full": dict(funcs=ALL_FUNCS,
                 seeds=int(CFG["ablation"]["seeds"]),
                 budget=int(CFG["ablation"]["budget"]), variants=ABLATION),
}

# Revised sampler configuration comes directly from ablation_settings.yaml.
LOGISTIC = CFG["ablation"]["logistic_kwargs"]

# Per-function selected Logistic/Hypersphere tree hyperparameters from the paper's table.
PARAMS = CFG["ablation"]["selected_hyperparameters"]
HKEYS = ("ntrees", "top_k", "alpha", "drop_factor", "explore_constant_min")
import hashlib
SETUP = "unified_" + hashlib.sha256(json.dumps({
    "sampler": LOGISTIC, "hyper": PARAMS,
    "budget": CFG["ablation"]["budget"]
}, sort_keys=True).encode()).hexdigest()[:12]

def _init_worker(params):
    global PARAMS
    PARAMS = params

# ------------------------------------------------------------------ problems
class BudgetExceeded(Exception): pass

class Counted:
    """Objective wrapper: hard budget, best-so-far trace, objective-time accounting."""
    def __init__(self, f, budget):
        self.f, self.budget, self.n = f, budget, 0
        self.best, self.trace, self.t_obj = np.inf, np.empty(budget), 0.0
    def __call__(self, x):                               # MCTS API: x -> (x_relaxed, score)
        if self.n >= self.budget: raise BudgetExceeded
        x = np.asarray(x, float); t0 = time.perf_counter()
        v = float(self.f(x)); self.t_obj += time.perf_counter() - t0
        self.best = min(self.best, v); self.trace[self.n] = self.best; self.n += 1
        return x, v

def make_problem(fid, inst_seed=1234):
    """'F9' = original; 'F9_S' = shifted; 'F9_R' = rotated; 'F9_SR' = shifted + rotated (used by 06_Baseline_Comparison;
    the ablation itself runs the original functions).  Shift o and rotation Q come from one fixed seed."""
    base, _, suf = fid.partition("_"); shift, rot = "S" in suf, "R" in suf
    cfg = dict(CFG[base]); d = int(cfg["dim"])
    lb, ub = np.full(d, float(cfg["lb"])), np.full(d, float(cfg["ub"])); f = RAW[base]
    if shift or rot:
        if base not in CANON_OPT: raise ValueError(f"{base}: no shifted/rotated definition")
        rng = np.random.default_rng(inst_seed + int(base[1:])); span = ub - lb
        o = lb + 0.2 * span + 0.6 * span * rng.random(d)
        o = np.where(np.abs(o - (lb + ub) / 2) < 0.1 * span, o + 0.25 * span, o)   # keep clear of the centre
        Q, _ = np.linalg.qr(rng.normal(size=(d, d))); c = CANON_OPT[base]; f0 = f
        if rot and shift: f = lambda x, f0=f0, Q=Q, o=o, c=c: f0(Q @ (x - o) + c)
        elif shift:       f = lambda x, f0=f0, o=o, c=c: f0(x - o + c)
        else:             f = lambda x, f0=f0, Q=Q, c=c: f0(Q @ (x - c) + c)          # rotation about the optimum
    return f, lb, ub, cfg

# ------------------------------------------------------------------ one c-MCTS run
def run_cmcts(fobj, lb, ub, cfg, seed, opts):
    o = dict(BASE); o.update(opts); random.seed(seed); np.random.seed(seed)
    logger = logging.getLogger("ablation"); logger.handlers[:] = [logging.NullHandler()]
    logger.propagate = False; logger.setLevel(logging.CRITICAL)
    ntrees = o["ntrees"] or int(cfg.get("ntrees", 20)); top_k = o["top_k"] or int(cfg.get("top_k", 1))
    alpha, drop = float(cfg.get("alpha", 0.1)), float(cfg.get("drop_factor", 0.93))
    ec_min = float(cfg.get("explore_constant_min", 0.1)); fstar = cfg.get("global_min_value", 0.0)
    target = float(fstar) if fstar is not None else 0.0                   # known optimum (numerical guard), same in every row
    if not o["adaptive_b"]: alpha, drop = 0.0, 1.0                        # b frozen at b0
    a_min, a_max = (0.008, 0.08) if o["depth_scaling"] else (0.0, 0.0); b0 = 0.5
    mode = "logistic" if o["sampling"] == "logistic" else "hypersphere"
    d = len(lb)
    heads = U._latin(ntrees, lb, ub) if o["init"] == "lhs" else [lb + np.random.random(d) * (ub - lb) for _ in range(ntrees)]
    conf = {i: dict(a=float(a), b=b0, root_data=heads[i], head_data=None, lower_bounds=lb, upper_bounds=ub)
            for i, a in enumerate(np.linspace(a_min, a_max, ntrees))}
    common = dict(objfunc=fobj, logger=logger, nexpand=2, nsimulate=1, nplayouts=10, verbose=False,
                  sampling_mode=mode, logistic_kwargs=(LOGISTIC if mode == "logistic" else None), niterations=5)
    gkw = dict(common, explore_constant_min=ec_min, explore_constant_max=1e300, max_depth=12,
               patience=4, score_threshold_iterations=2)
    lkw = dict(common, max_depth=int(1e6), patience=1, score_threshold_iterations=int(1e6),
               explore_constant_min=0.0, explore_constant_max=0.0)
    loc = dict(stagnation_threshold=2, alpha=alpha, target=target, aggressive_drop_factor=drop,
               epsilon=1e-30, n_iterations=10**9)
    try:
        gb = MCTSBatch(config_dict=conf, **gkw)
        if o["phases"] == "global_only":
            while True:                                                   # global trees keep restarting from their best
                n0 = getattr(fobj, "n", None)
                stats, _ = gb.run()
                if n0 is not None and fobj.n == n0: break                 # no evaluation happened -> would loop forever
                gb.config_dict = {i: dict(conf[i], root_data=np.asarray(stats[i]["parameter"])) for i in stats}
        else:
            top, tot = run_global_tree_batch(gb, top_k=top_k)
            lconf = {i: dict(a=r["a"], b=r["b"], root_data=r["parameter"], head_data=None,
                             lower_bounds=r["lb"], upper_bounds=r["ub"]) for i, r in top.items()}
            run_local_tree_batch(MCTSBatch(config_dict=lconf, **lkw), top, fobj, logger, total_evals_sofar=tot, **loc)
    except BudgetExceeded:
        pass

CKPT = [100, 300, 1000, 3000, 6000, 10000, 20000]
def sampler_settings(fam):
    return "hypersphere" if fam != "logistic" else dict(LOGISTIC)
def run_task(task):
    key, fid, seed, budget = task
    f, lb, ub, cfg = make_problem(fid); obj = Counted(f, budget); fam = VARIANTS[key][1]["sampling"]
    if PARAMS: cfg = dict(cfg, **PARAMS[fam][fid])                        # hyper-parameters of the paper table for this family and function
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):                       # the library prints every round
        run_cmcts(obj, lb, ub, cfg, seed, VARIANTS[key][1])
    fstar = cfg.get("global_min_value", 0.0)
    return dict(variant=key, label=VARIANTS[key][0], fid=fid, seed=seed, budget=budget, dim=len(lb), setup=SETUP, hyper={k: cfg[k] for k in HKEYS}, sampler=sampler_settings(fam),
                best=float(obj.best), fstar=float(fstar), evals=obj.n, wall=time.perf_counter() - t0,
                t_obj=obj.t_obj,
                ckpt={str(c): float(obj.trace[min(c, obj.n) - 1]) for c in CKPT if c <= budget and obj.n > 0})

# ------------------------------------------------------------------ results file (resumable)
def read_rows(path):
    """All readable rows of a JSONL file.  Blank / half-written lines (a run killed mid-write) are skipped and
    variant names from earlier result files are translated to the current names (ALIASES)."""
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try: r = json.loads(l)
            except ValueError: continue
            if not isinstance(r, dict): continue
            if r.get("variant") in ALIASES:
                r["variant"] = ALIASES[r["variant"]]; r["label"] = VARIANTS[r["variant"]][0]
            rows.append(r)
    return rows

def ensure_newline(path):
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb") as fh: fh.seek(-1, os.SEEK_END); last = fh.read(1)
        if last != b"\n":
            with open(path, "ab") as fh: fh.write(b"\n")

def expand_funcs(tokens):
    out = []
    for t in tokens:
        if t == "all": out += ALL_FUNCS
        elif t in ("unimodal", "multimodal", "fixed"): out += [f for f in ALL_FUNCS if CATEGORY[f] == t]
        elif t in CFG: out.append(t)
        else: sys.exit(f"unknown function / category '{t}'; use F1..F23, unimodal, multimodal, fixed or all")
    return list(dict.fromkeys(out))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS); ap.add_argument("--funcs", nargs="+")
    ap.add_argument("--variants", nargs="+"); ap.add_argument("--seeds", type=int)
    ap.add_argument("--budget", type=int); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="ablation_results.jsonl"); ap.add_argument("--list", action="store_true")

    if len(sys.argv) == 1: ap.print_help(); return                     # bare call: show help, never start a long run by accident
    a = ap.parse_args()
    global PARAMS, SETUP
    PARAMS = CFG["ablation"]["selected_hyperparameters"]
    if a.list:
        print("hyper-parameters:", "ablation_settings.yaml", "| setup tag:", SETUP)
        print("logistic sampler:", sampler_settings("logistic"))
        print("rows (default for --preset full):")
        for k in ABLATION: print(f"  {k:26s} {VARIANTS[k][0]}")
        for c in ("unimodal", "multimodal", "fixed"):
            print(f"{c:11s}", " ".join(f for f in ALL_FUNCS if CATEGORY[f] == c))
        print("presets:", {k: {x: (v if x != 'variants' else len(v)) for x, v in p.items() if x != 'funcs'} | dict(n_funcs=len(p['funcs'])) for k, p in PRESETS.items()}); return
    p = dict(PRESETS[a.preset or "full"])                        # anything not given on the command line comes from the preset (default: full)
    if a.funcs: p["funcs"] = expand_funcs(a.funcs)
    for k in ("variants", "seeds", "budget"):
        if getattr(a, k) is not None: p[k] = getattr(a, k)
    p["variants"] = list(dict.fromkeys(ALIASES.get(v, v) for v in p["variants"]))   # old names (full, no_logistic, ...) still accepted
    bad = [v for v in p["variants"] if v not in VARIANTS]
    if bad: sys.exit(f"unknown variants {bad}; see --list")
    done = {(r["variant"], r["fid"], r["seed"], r["budget"]) for r in read_rows(a.out) if "variant" in r and r.get("setup") == SETUP and r.get("evals") == r.get("budget") and "error" not in r}   # rows of other settings are not reused
    T = [(v, f, s, p["budget"]) for s in range(p["seeds"]) for f in p["funcs"] for v in p["variants"]
         if (v, f, s, p["budget"]) not in done]
    print(f"{len(T)} runs to do ({len(done)} already in {a.out} with setup {SETUP}); jobs={a.jobs}", flush=True)
    if not T: return
    ensure_newline(a.out); t0 = time.time()
    with Pool(a.jobs, initializer=_init_worker, initargs=(PARAMS,)) as pool, open(a.out, "a") as out:
        for i, r in enumerate(pool.imap_unordered(run_task, T, chunksize=1), 1):
            out.write(json.dumps(r) + "\n"); out.flush()
            print(f"[{i}/{len(T)}] {r['variant']:26s} {r['fid']:4s} seed={r['seed']} best={r['best']:.3e} "
                  f"({r['wall']:.0f}s, {time.time()-t0:.0f}s elapsed)", flush=True)

if __name__ == "__main__":
    main()
