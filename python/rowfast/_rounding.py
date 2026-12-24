"""How the installed SciPy and scikit-learn round sums of products.

``sum + a * b`` can be rounded once, by a fused multiply-add instruction, or
twice. Which one happens is decided by the compiler that built SciPy and
scikit-learn: on ARM it is normally the first, on x86-64 the second. The last
bit of the results depends on it, so it is measured rather than guessed.
"""

import copy
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_array
from scipy.special import expit
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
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
def expit_is_system():
    """Whether scipy.special.expit gives the same bits as the C library.

    Some SciPy builds bring an exp function of their own.
    """
    r = np.random.default_rng(3)
    x = np.concatenate([r.normal(size=2000) * s for s in (0.1, 1, 5, 50)])
    return np.array_equal(expit(x), [_core.expit(v) for v in x.tolist()])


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


# Dense products ----------------------------------------------------------------


def aligned(a, offset=0):
    """Copy of a that starts `offset` bytes after a 64-byte boundary."""
    a = np.asarray(a)
    order = "C" if a.flags.c_contiguous else "F"
    buf = np.empty(a.nbytes + 128, dtype=np.uint8)
    start = -buf.ctypes.data % 64 + offset
    out = buf[start : start + a.nbytes].view(a.dtype).reshape(a.shape, order=order)
    out[...] = a
    return out


@lru_cache
def blas_depends_on_placement():
    """Whether x @ c changes with the position of x and c in memory.

    True for Apple's Accelerate on Intel. scikit-learn's own last digit then
    varies between calls with the same row.
    """
    r = np.random.default_rng(4)
    for n in (5, 9, 17, 33, 47, 130):
        for k in (1, 3):
            for _ in range(5):
                x, c = r.normal(size=(1, n)), r.normal(size=(k, n))
                ref = aligned(x) @ aligned(c).T
                for i in range(0, 64, 16):
                    for j in range(0, 64, 16):
                        if not np.array_equal(ref, aligned(x, i) @ aligned(c, j).T):
                            return True
    return False


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.all((a == b) | ((a != a) & (b != b))))


def result_of(est, method, row, got):
    """scikit-learn's result for a one-row input.

    Where the BLAS library depends on the placement of arrays and the result is
    not `got`, a dense linear model is asked again with its input and
    coefficients on 64-byte boundaries, which is where rowfast keeps them.
    """
    want = getattr(est, method)(row)
    want = (want.toarray() if hasattr(want, "toarray") else np.asarray(want))[0]
    if same(got, want) or not blas_depends_on_placement():
        return want
    steps = [est]
    while type(steps[-1]) is Pipeline:
        steps[-1:] = [s for _, s in steps[-1].steps if s is not None and s != "passthrough"]
    x = row
    for s in steps[:-1]:
        x = s.transform(x)
    if not hasattr(steps[-1], "coef_") or hasattr(x, "toarray"):
        return want
    model = copy.copy(steps[-1])
    model.coef_ = aligned(model.coef_)
    return np.asarray(getattr(model, method)(aligned(np.asarray(x, dtype=np.float64))))[0]
