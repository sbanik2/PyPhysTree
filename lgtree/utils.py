import numpy as np
from pyDOE import lhs
from typing import List, Tuple, Dict, Any, Optional
from random import random
from sklearn.linear_model import LogisticRegression
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar

# ============================================================
# 1. Latin Hypercube Sampling
# ============================================================

def _latin(npoints: int, lb: List[float], ub: List[float]) -> List[np.ndarray]:
    """
    Use Latin Hypercube Sampling to generate initial points for MCTS.
    """
    lb_arr = np.asarray(lb, dtype=float)
    ub_arr = np.asarray(ub, dtype=float)
    dim = len(ub_arr)

    samples_LH = lhs(dim, samples=npoints)
    seedpoints = [lb_arr + samp * (ub_arr - lb_arr) for samp in samples_LH]
    return seedpoints


# ============================================================
# 2. Adaptive window scaling for 'b' (search window)
# ============================================================

def adaptive_window_scaling(
    w_prev: float,
    f_prev: float,
    f_curr: float,
    f_target: float = 0.0,
    eps: float = 1e-8,
    alpha: float = 1.0,
    aggressive_drop: float = 0.5,
) -> float:
    """
    Adaptive window update with fallback aggressive reduction.
    """
    prev_dist = abs(f_prev - f_target) + eps
    curr_dist = abs(f_curr - f_target) + eps

    if f_curr < f_prev:
        ratio = curr_dist / prev_dist
        ratio = max(ratio, eps)
        decay_factor = ratio ** alpha
    else:
        decay_factor = aggressive_drop

    w_new = w_prev * decay_factor
    return max(w_new, eps)


# ============================================================
# Depth scaling and basic hypersphere step
# ============================================================

def Depthscale(depth: int, a: float = 0.01, b: float = 0.5) -> float:
    """
    Depth-based radius scaling: s(depth) = b * exp(-a * depth^2)
    """
    scale = b * np.exp(-a * depth ** 2)
    return float(scale)


def _hypersphere_step_reduced(
    x_r: np.ndarray,
    depth: int,
    a: float,
    b: float,
) -> np.ndarray:
    """
    Standard isotropic hypersphere step in reduced coordinates [0,1]^d.
    """
    x_r = np.asarray(x_r, dtype=float)
    dim = x_r.shape[0]

    r_max = Depthscale(depth, a=a, b=b)
    if r_max <= 0.0:
        return np.clip(x_r, 0.0, 1.0)

    # Isotropic direction
    u = np.random.normal(0.0, 1.0, dim)
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        u = np.ones(dim, dtype=float)
        norm = np.sqrt(float(dim))

    # Volume-uniform radius
    xi = random()
    r = r_max * (xi ** (1.0 / float(dim)))

    x_step = (r / norm) * u
    x_new_r = x_r + x_step
    x_new_r = np.clip(x_new_r, 0.0, 1.0)
    return x_new_r


# ============================================================
# 3. Logistic Surrogate: A Directional Sampler
# ============================================================

class DirectionalLogisticSurrogate:
    """
    Implements the coupled Logistic Regression surrogate for directional sampling.
    """

    def __init__(self, dim: int, rbf_count: int = 10, history_window: int = 100):
        self.dim = dim
        self.rbf_count = rbf_count
        self.history_window = history_window
        
        # History storage: deltas (trial - center) and labels (1 for success, 0 for failure)
        self.history_deltas: List[np.ndarray] = []
        self.history_labels: List[int] = []
        
        # Models
        self.model_dir = LogisticRegression(solver='liblinear', warm_start=True)
        self.model_dist = LogisticRegression(solver='liblinear', warm_start=True)
        self.is_fitted = False
        
        # RBF Centers (initialized lazily or static)
        # We assume reduced space distance usually < 0.5, but we can scale dynamically
        self.rbf_centers = np.linspace(0.0, 0.5, self.rbf_count)

    def _get_rbf_features(self, r: float) -> np.ndarray:
        """Projects scalar distance r into RBF feature space."""
        # phi_i(r) = exp(-(r - c_i)^2)
        # We also create a vector of distances for batch processing
        return np.exp(-((r - self.rbf_centers) ** 2) * 100.0) # *100 scales width

    def update(self, delta: np.ndarray, success: bool):
        """Adds a new observation to history."""
        self.history_deltas.append(delta)
        self.history_labels.append(1 if success else 0)
        
        # Maintain window size
        if len(self.history_deltas) > self.history_window:
            self.history_deltas.pop(0)
            self.history_labels.pop(0)

    def train(self):
        """Trains the two logistic regression models on current history."""
        if len(self.history_labels) < 10:  # Minimum data requirement
            return

        deltas = np.array(self.history_deltas)
        labels = np.array(self.history_labels)
        
        # 1. Directional Features: sign(delta)
        # Use simple epsilon to avoid sign(0) issues
        X_dir = np.sign(deltas + 1e-9)
        
        # 2. Distance Features: RBFs of norm(delta)
        norms = np.linalg.norm(deltas, axis=1)
        X_dist = np.array([self._get_rbf_features(r) for r in norms])

        # Fit models (catch errors if only one class exists in history)
        try:
            if len(np.unique(labels)) > 1:
                self.model_dir.fit(X_dir, labels)
                self.model_dist.fit(X_dist, labels)
                self.is_fitted = True
        except Exception:
            # Fallback if fitting fails (e.g. convergence issues)
            self.is_fitted = False

    def _optimize_direction_hill_climbing(self, current_weights: np.ndarray) -> np.ndarray:
        """
        Stochastic hill-climbing to find optimal u = sign(delta).
        """
        # Start from the direction suggested by the weights themselves
        best_u = np.sign(current_weights)
        # Handle zeros in weights
        best_u[best_u == 0] = 1.0
        
        # Calculate score: w^T * u
        current_score = np.dot(current_weights, best_u)
        
        # Iteratively try flipping dimensions
        # (Since this is a linear model, the optimal is actually just sign(weights),
        # but we implement the hill climber as described to allow for stochasticity
        # or future non-linear extensions).
        max_iters = self.dim * 2
        for _ in range(max_iters):
            # Pick a random dimension to flip
            idx = np.random.randint(0, self.dim)
            candidate_u = best_u.copy()
            candidate_u[idx] *= -1
            
            candidate_score = np.dot(current_weights, candidate_u)
            
            if candidate_score > current_score:
                best_u = candidate_u
                current_score = candidate_score
        
        return best_u

    def _sample_distance_inverse_transform(self, r_max: float) -> float:
        """
        Inverse Transform Sampling for step size r using the learned distance model.
        """
        if not self.is_fitted:
            return random() * r_max

        # Construct CDF via numerical integration
        # Create a grid of r values
        grid_size = 50
        r_grid = np.linspace(0, r_max, grid_size)
        
        # Predict P(success|r) for each r
        # Features for batch
        features = np.array([self._get_rbf_features(r) for r in r_grid])
        probs = self.model_dist.predict_proba(features)[:, 1] # Probability of class 1
        
        # Numerical integration (Cumulative Sum)
        cdf = np.cumsum(probs)
        cdf = cdf / cdf[-1] # Normalize
        
        # Inverse sampling
        target_p = random()
        
        # Use interpolation to invert CDF
        # Find index where cdf >= target_p
        idx = np.searchsorted(cdf, target_p)
        
        if idx == 0:
            return r_grid[0]
        if idx >= grid_size:
            return r_grid[-1]
            
        # Linear interpolation between idx-1 and idx
        r0, r1 = r_grid[idx-1], r_grid[idx]
        c0, c1 = cdf[idx-1], cdf[idx]
        
        # r = r0 + (target - c0) * (r1 - r0) / (c1 - c0)
        return r0 + (target_p - c0) * (r1 - r0) / (c1 - c0)

    def generate_proposal(self, x_current: np.ndarray, r_max: float) -> np.ndarray:
        """
        Generate a new trial point using the trained surrogate.
        """
        if not self.is_fitted:
            # Fallback to heuristics if model not ready
            return self._heuristic_proposal(x_current, r_max)

        # 1. Optimize Direction
        # Get weights w_dir from model (coef_ is shape (1, n_features))
        weights = self.model_dir.coef_[0]
        u_opt = self._optimize_direction_hill_climbing(weights)
        
        # Add slight noise to direction to ensure exploration (probabilistic nature)
        if random() < 0.1:
            flip_idx = np.random.randint(0, self.dim)
            u_opt[flip_idx] *= -1

        # 2. Sample Step Size
        r_opt = self._sample_distance_inverse_transform(r_max)
        
        # Construct Step
        # u is a sign vector, normalize it to unit vector for direction
        u_norm = u_opt / np.linalg.norm(u_opt)
        
        # New point
        x_new = x_current + r_opt * u_norm
        return np.clip(x_new, 0.0, 1.0)

    def _heuristic_proposal(self, x_current: np.ndarray, r_max: float) -> np.ndarray:
        """
        Bootstrapping phase: Physical heuristics.
        """
        strategy = random()
        
        if strategy < 0.33:
            # 1. Momentum/Center bias (simplified as random step towards 0.5)
            direction = 0.5 - x_current
            dist = np.linalg.norm(direction)
            if dist > 1e-6:
                direction /= dist
            r = random() * r_max
            return np.clip(x_current + r * direction, 0.0, 1.0)
            
        elif strategy < 0.66:
            # 2. Diagonal Extrema exploration
            # Pick a random corner
            corner = np.random.randint(0, 2, self.dim).astype(float)
            direction = corner - x_current
            dist = np.linalg.norm(direction)
            if dist > 1e-6:
                direction /= dist
            r = random() * r_max
            return np.clip(x_current + r * direction, 0.0, 1.0)
            
        else:
            # 3. Pure random (Hypersphere fallback)
            return _hypersphere_step_reduced(x_current, 0, 0.01, r_max)  # Dummy depth/a params


# ============================================================
# 4. Unified Perturbate: hypersphere and logistic sampling
# ============================================================
# The original directional logistic surrogate above is retained for the
# optional legacy mode and the paper's tree-wide "repo" mixture.
# There is one Perturbate class; the revised node-local model and mixed
# tree-wide proposals use its internal state and shared interface.

class _NodeLogisticState:
    def __init__(self):
        self.D, self.Y, self.n = [], [], 0
        self.x = self.parent_x = self.parent_sign = None
        self.dir = self.dist = None
        self.trained = False
        self.since = 0
        self.g = self.cdf = None
        self.arm = None
        self.rmax = 1.0


class Perturbate:
    """Unified hypersphere and revised logistic sampler with the original public API.

    Logistic mode defaults to the revised paper implementation. The previous
    pooled-logistic behavior remains available with sampler_version="legacy".
    No changes to MCTS.py or lgtree.py are needed: both already forward the
    node context and ``logistic_kwargs`` to this class.

    New sampler configuration uses the names in the benchmark runners:
    n_rbf, rbf_width, rbf_relative, retrain_after, n_boot, p_logistic,
    p_reverse, grid, global_mix, global_model, global_window, global_retrain,
    unit_steps, adapt_mix (also adaptive_mix), and window. These are also accepted directly
    via the existing **logistic_kwargs interface.
    """

    def __init__(self, lb, ub, sampling_mode="hypersphere", a=4e-2,
                 b=0.5, rng=None, **logistic_kwargs):
        self.lb = np.asarray(lb, dtype=float)
        self.ub = np.asarray(ub, dtype=float)
        if self.lb.shape != self.ub.shape:
            raise ValueError("lb and ub must have the same shape in Perturbate.")
        self.dim = int(len(self.ub))
        self.mode = sampling_mode.lower().strip()
        if self.mode not in ("hypersphere", "logistic"):
            raise ValueError(f"Unknown sampling_mode: {sampling_mode}")
        self.a = float(a)
        self.b = float(b)
        self.rng = rng or np.random.default_rng()
        self.surrogate = None
        if self.mode == "logistic" and logistic_kwargs.get("sampler_version", "paper") == "legacy":
            self.surrogate = DirectionalLogisticSurrogate(
                dim=self.dim,
                rbf_count=logistic_kwargs.get("rbf_count", 10),
                history_window=logistic_kwargs.get("history_window", 100),
            )
        self.sampler_version = logistic_kwargs.get("sampler_version", "paper")
        if self.sampler_version not in ("paper", "legacy"):
            raise ValueError("sampler_version must be 'paper' or 'legacy'")
        if self.mode != "logistic" or self.sampler_version == "legacy":
            return
        from collections import deque
        self.n_rbf = int(logistic_kwargs.get("n_rbf", 50))
        self.rbf_width = float(logistic_kwargs.get("rbf_width", 1.0))
        self.rbf_relative = float(logistic_kwargs.get("rbf_relative", 1.5))
        self.retrain_after = int(logistic_kwargs.get("retrain_after", 5))
        self.n_boot = int(logistic_kwargs.get("n_boot", 6))
        self.p_logistic = float(logistic_kwargs.get("p_logistic", 0.5))
        self.p_reverse = float(logistic_kwargs.get("p_reverse", 0.05))
        self.grid = int(logistic_kwargs.get("grid", 2001))
        self.global_mix = float(logistic_kwargs.get("global_mix", 0.0))
        self.global_model = logistic_kwargs.get("global_model", "d")
        self.global_window = int(logistic_kwargs.get("global_window", 100))
        self.global_retrain = int(logistic_kwargs.get("global_retrain", 5))
        self.unit_steps = bool(logistic_kwargs.get("unit_steps", False))
        self.adaptive_mix = bool(logistic_kwargs.get("adapt_mix", logistic_kwargs.get("adaptive_mix", False)))
        self.window = int(logistic_kwargs.get("window", 0))
        if self.n_rbf < 2 or self.grid < 2 or self.global_window < 1:
            raise ValueError("n_rbf and grid must be >=2; global_window >=1")
        if self.global_model not in ("d", "repo"):
            raise ValueError("global_model must be 'd' or 'repo'")
        self.nodes = {}
        self.cnt = {"log": [0, 0], "hyp": [0, 0]}
        self.win = deque(maxlen=self.global_window)
        self.gm = None
        self.gsince = 0
        self.repo = (DirectionalLogisticSurrogate(
            dim=self.dim, rbf_count=10, history_window=self.global_window)
            if self.global_mix > 0 and self.global_model == "repo" else None)

    def _to_reduced(self, x):
        x = np.asarray(x, dtype=float)
        denom = self.ub - self.lb
        denom = np.where(denom == 0.0, 1e-12, denom)
        return (x - self.lb) / denom

    def _from_reduced(self, x_r):
        x_r = np.asarray(x_r, dtype=float)
        return x_r * (self.ub - self.lb) + self.lb

    def _generate_legacy(self, parameter, depth):
        x_center_r = self._to_reduced(np.asarray(parameter, dtype=float))
        r_max = Depthscale(depth, a=self.a, b=self.b)
        if self.mode == "logistic" and self.surrogate is not None:
            self.surrogate.train()
            x_new_r = self.surrogate.generate_proposal(x_center_r, r_max)
        else:
            x_new_r = _hypersphere_step_reduced(
                x_center_r, depth, a=self.a, b=self.b)
        return self._from_reduced(x_new_r)

    def _record_legacy(self, node_id, x_center, x_trial, f_trial, f_ref):
        if self.mode != "logistic" or self.surrogate is None:
            return
        delta = self._to_reduced(x_trial) - self._to_reduced(x_center)
        self.surrogate.update(delta, f_trial < f_ref)

    def _state(self, node_id, parent_id, x_r):
        s = self.nodes.get(node_id)
        if s is None:
            s = self.nodes[node_id] = _NodeLogisticState()
            p = self.nodes.get(parent_id)
            if p is not None:
                if p.x is not None:
                    s.parent_x = p.x.copy()
                if p.trained and p.dir is not None:
                    s.parent_sign = np.sign(p.dir.coef_[0])
        s.x = x_r.copy()
        return s

    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _step(x_r, u, rmax, uniform_r, r=None):
        if u is None:
            return None
        norm = np.linalg.norm(u)
        if norm < 1e-32:
            return None
        if uniform_r:
            r = random() * rmax
        return np.clip(x_r + r * u / norm, 0.0, 1.0)

    def _hyper(self, x_r, depth):
        return _hypersphere_step_reduced(x_r, depth, a=self.a, b=self.b)

    def _features(self, rt, rmax=None):
        c = np.linspace(0.0, 1.0, self.n_rbf)
        width = ((self.rbf_relative / (self.n_rbf - 1)) ** 2
                 if self.rbf_relative > 0 else
                 self.rbf_width / rmax ** 2 if rmax is not None else
                 self.rbf_width)
        return np.exp(-((np.asarray(rt)[:, None] - c[None, :]) ** 2) / width)

    def _train(self, s, rmax):
        if not s.D:
            return False
        delta = np.array(s.D[-self.window:] if self.window > 0 else s.D)
        y = np.array(s.Y[-self.window:] if self.window > 0 else s.Y)
        if y.min() == y.max():
            return False
        rt = np.linalg.norm(delta, axis=1) / rmax
        try:
            dm = LogisticRegression(max_iter=10000).fit(np.sign(delta), y)
            sm = LogisticRegression(max_iter=10000).fit(self._features(rt, rmax), y)
        except Exception:
            return False
        g = np.linspace(0.0, 1.0, self.grid)
        P = sm.predict_proba(self._features(g, rmax))[:, 1]
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(g))])
        if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
            return False
        s.dir, s.dist, s.g, s.cdf, s.trained, s.since = dm, sm, g, cdf / cdf[-1], True, 0
        return True

    def _direction(self, dm, d):
        import random as pyrandom
        w, b = dm.coef_[0], dm.intercept_[0]
        u = np.sign(w)
        p = max(self._sig(w @ u + b), 1e-300)
        for _ in range(d // 5):
            un = u.copy()
            i = pyrandom.randint(0, d - 1)
            un[i] *= -1
            pn = self._sig(w @ un + b)
            if pn > p or pn / p > pyrandom.random():
                u, p = un, max(pn, 1e-300)
        if pyrandom.random() < self.p_reverse:
            u = -u
        return (np.ones(d) if self.unit_steps else
                np.abs(np.random.normal(0.0, 1.0, d))) * u

    def _local(self, s, x_r, rmax):
        s.since += 1
        if s.since > self.retrain_after or not s.trained:
            if not self._train(s, rmax):
                return None
        u = self._direction(s.dir, len(x_r))
        r = rmax * float(np.interp(random(), s.cdf, s.g))
        return self._step(x_r, u, rmax, uniform_r=False, r=r)

    def _fit_global(self):
        if len(self.win) < 10:
            return False
        sg = np.array([w[0] for w in self.win])
        rt = np.array([w[1] for w in self.win])
        y = np.array([w[2] for w in self.win])
        if y.min() == y.max():
            return False
        try:
            dm = LogisticRegression(max_iter=10000).fit(sg, y)
            sm = LogisticRegression(max_iter=10000).fit(self._features(rt), y)
        except Exception:
            return False
        g = np.linspace(0.0, 1.0, self.grid)
        P = sm.predict_proba(self._features(g))[:, 1]
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(g))])
        if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
            return False
        self.gm = (dm, g, cdf / cdf[-1])
        self.gsince = 0
        return True

    def _global(self, x_r, rmax):
        self.gsince += 1
        if self.gm is None or self.gsince >= self.global_retrain:
            if not self._fit_global() and self.gm is None:
                return None
        dm, g, cdf = self.gm
        u = self._direction(dm, len(x_r))
        r = rmax * float(np.interp(random(), cdf, g))
        return self._step(x_r, u, rmax, uniform_r=False, r=r)

    def generate_new_parameter(self, parameter, depth, node_id=None, parent_id=None):
        if self.mode != "logistic" or self.sampler_version == "legacy":
            return self._generate_legacy(parameter, depth)
        import random as pyrandom
        x_r = self._to_reduced(np.asarray(parameter, float))
        d = len(x_r)
        # Mirror the original revised benchmark mixture: the repo-wide branch
        # is checked before the root/depth fallback.
        if (self.repo is not None and node_id is not None
                and pyrandom.random() < self.global_mix):
            self.repo.train()
            return self._from_reduced(self.repo.generate_proposal(
                x_r, Depthscale(depth, a=self.a, b=self.b)))
        if node_id is None or depth < 1:
            return self._from_reduced(self._hyper(x_r, depth))
        rmax = Depthscale(depth, a=self.a, b=self.b)
        s = self._state(node_id, parent_id, x_r)
        s.rmax = rmax
        k = s.n
        absn = lambda: np.abs(np.random.normal(0.0, 1.0, d))
        if k < self.n_boot:
            if k == 0:
                u = None if s.parent_x is None else x_r - s.parent_x
            elif k == 1:
                u = None if s.parent_sign is None else absn() * s.parent_sign
            elif k == 2:
                u = absn() * np.sign(x_r - 0.5)
            elif k == 3:
                u = -absn() * np.sign(x_r - 0.5)
            elif k == 4:
                u = np.ones(d)
            else:
                u = -np.ones(d)
            x_new = self._step(x_r, u, rmax, uniform_r=True)
        else:
            if self.adaptive_mix:
                (sl, nl), (sh, nh) = self.cnt["log"], self.cnt["hyp"]
                use_log = (pyrandom.betavariate(sl + 1, nl - sl + 1) >
                           pyrandom.betavariate(sh + 1, nh - sh + 1))
            else:
                use_log = pyrandom.random() < self.p_logistic
            x_new = None
            if use_log:
                if (self.repo is None and self.global_mix > 0 and
                        pyrandom.random() < self.global_mix):
                    x_new = self._global(x_r, rmax)
                if x_new is None:
                    x_new = self._local(s, x_r, rmax)
            s.arm = "log" if x_new is not None else "hyp"
        if x_new is None:
            x_new = self._hyper(x_r, depth)
        return self._from_reduced(x_new)

    def record_outcome(self, node_id, x_center, x_trial, f_trial, f_ref):
        if self.mode != "logistic" or self.sampler_version == "legacy":
            return self._record_legacy(node_id, x_center, x_trial,
                                       f_trial, f_ref)
        s = self.nodes.get(node_id)
        if s is None:
            return
        delta = self._to_reduced(x_trial) - self._to_reduced(x_center)
        label = int(f_trial < f_ref)
        s.D.append(delta)
        s.Y.append(label)
        s.n += 1
        if s.arm:
            self.cnt[s.arm][0] += label
            self.cnt[s.arm][1] += 1
            s.arm = None
        if self.repo is not None:
            self.repo.update(delta, bool(label))
        self.win.append((np.sign(delta),
                         float(np.linalg.norm(delta)) / max(s.rmax, 1e-12), label))
