"""How the installed SciPy and scikit-learn round sums of products.

``sum + a * b`` can be rounded once, by a fused multiply-add instruction, or
twice. Which one happens is decided by the compiler that built SciPy and
scikit-learn: on ARM it is normally the first, on x86-64 the second. The last
bit of the results depends on it, so it is measured rather than guessed.
"""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_array
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import normalize

from . import _core
from ._predictor import UnsupportedStepError

_TRIALS = 8


def _decide(what, trials):
    """trials: pairs (observed, function of fused giving the expected value)."""
    for fused in (False, True):
        if all(np.array_equal(seen, expected(fused)) for seen, expected in trials):
            return fused
    raise UnsupportedStepError(
        f"this build of SciPy or scikit-learn rounds {what} in a way rowfast does not know"
    )


@lru_cache
def sparse_product_is_fused(k, ndim):
    """For sparse row @ coefficients with k outputs, given as ndim-D array."""
    r = np.random.default_rng(0)
    k = min(k, 64)
    trials = []
    for _ in range(_TRIALS):
        x, c = r.normal(size=23), r.normal(size=(k, 23))
        row = csr_array((x, np.arange(23), [0, 23]), shape=(1, 23))
        seen = row @ c[0] if ndim == 1 else (row @ c.T)[0]
        trials.append((seen, lambda f, x=x, c=c: [_core.dot(x, q, f) for q in c]))
    return _decide("sparse products", trials)


@lru_cache
def norm_is_fused():
    """For the l2 norm of a sparse row."""
    r = np.random.default_rng(1)
    trials = []
    for _ in range(_TRIALS):
        x = r.normal(size=23)
        row = csr_array((x.copy(), np.arange(23), [0, 23]), shape=(1, 23))
        trials.append(
            (normalize(row).data, lambda f, x=x: x / np.sqrt(_core.dot(x, x, f)))
        )
    return _decide("norms", trials)


@lru_cache
def boosting_is_fused():
    """For the running sum of gradient-boosted trees."""
    r = np.random.default_rng(2)
    X = r.normal(size=(40, 3)).astype(np.float32)
    m = GradientBoostingRegressor(n_estimators=12, max_depth=2, init="zero", random_state=0)
    m.fit(X, X.sum(axis=1) + r.normal(size=40))
    leaves = np.array([t.tree_.predict(X)[:, 0] for t in m.estimators_[:, 0]]).T
    rate = np.full(12, m.learning_rate)
    # dot starts from 0 and adds rate * value tree by tree.
    trials = [
        (seen, lambda f, v=v: _core.dot(rate, np.ascontiguousarray(v), f))
        for seen, v in zip(m.predict(X), leaves)
    ]
    return _decide("boosted trees", trials)
