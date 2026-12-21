"""Smoke test: both samplers run end to end on a small sphere problem."""
import logging
import random

import numpy as np
import pytest

from lgtree import run_optimisation_mcts


def sphere(x):
    return x, float(np.sum(np.asarray(x) ** 2))


@pytest.mark.parametrize("mode", ["hypersphere", "logistic"])
def test_runs_and_improves(mode):
    random.seed(0)
    np.random.seed(0)
    score, params = run_optimisation_mcts(
        objfunc=sphere,
        logger=logging.getLogger("smoke"),
        lb=[-5.0] * 3,
        ub=[5.0] * 3,
        ntrees=3,
        top_k=1,
        n_total_evals=300,
        sampling_mode=mode,
    )
    assert np.isfinite(score)
    assert score < 1.0
    assert len(params) == 3
