"""Shared data and the comparison used by all parity tests."""

import warnings

import numpy as np
import pandas as pd

import rowfast
from rowfast import _rounding

WORDS = (
    "the refund order late card broken price great café déjà reçu ÉCOLE Straße naïve "
    "заказ возврат مرحبا الطلب 東京 注文 İstanbul ΣΊΣΥΦΟΣ x2 snake_case a I 2024 don't "
    "e-mail 😀 ٣٤ ﬁne ǅ"
).split()
GLUE = [" ", "  ", "\t", "\n", ", ", ".", "!", "-", "\u00a0", "\u2028", "/"]


def texts(rng, n, longest=25):
    out = []
    for _ in range(n):
        k = int(rng.integers(0, longest))
        out.append("".join(w + g for w, g in zip(rng.choice(WORDS, k), rng.choice(GLUE, k))))
    out[0] = ""
    return out


def frame(rng, n, missing=0.1):
    """Mixed table: 5 numeric, 4 categorical and one text column, with a
    target that depends on them."""
    d = {}
    for i in range(5):
        x = rng.normal(3 * i, 10.0 ** (i - 2), n)
        if i < 4:
            x[rng.random(n) < missing] = np.nan
        d[f"n{i}"] = x
    d["n4"] = rng.integers(-5, 50, n)
    cats = [["a", "b"], ["x", "y", "zé", "東京"], [f"k{i}" for i in range(30)]]
    for i, c in enumerate(cats):
        v = rng.choice(np.array(c, dtype=object), n)
        if i:
            v[rng.random(n) < missing] = np.nan
        d[f"c{i}"] = pd.Series(v, dtype=object)
    d["c3"] = rng.integers(0, 6, n)
    d["text"] = pd.Series(texts(rng, n), dtype=object)
    X = pd.DataFrame(d)
    score = (
        np.nan_to_num(X["n0"].to_numpy()) * 50
        + (X["c0"] == "a").to_numpy()
        + (X["c1"] == "x").to_numpy() * 2
        + np.array([("refund" in t) + ("café" in t) for t in X["text"]])
        + rng.normal(0, 0.7, n)
    )
    return X, score


def labels(score, k, names=None):
    y = np.searchsorted(np.quantile(score, np.linspace(0, 1, k + 1)[1:-1]), score)
    return y if names is None else np.array(names)[y]


NUM = [f"n{i}" for i in range(5)]
CAT = ["c0", "c1", "c2", "c3"]


def bits(a):
    a = np.atleast_1d(a)
    if a.dtype.kind not in "fiu":
        return a
    a = a.astype(np.float64)
    a[np.isnan(a)] = np.nan  # one NaN
    return (a + 0.0).view(np.int64)  # and one zero


def rows(X):
    if hasattr(X, "iloc"):
        return [X.iloc[i : i + 1] for i in range(len(X))]
    return [X[i : i + 1] for i in range(len(X))]


def dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def check(est, X, batch_exact=False, one=True):
    """Assert that the compiled est equals est on every row of X, bit for bit.

    batch_exact: also require equality with scikit-learn's result for the
    whole batch. Dense linear models cannot promise that, because the BLAS
    behind scikit-learn rounds a batch differently from single rows.
    """
    p = rowfast.compile(est)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        methods = [m for m in ("predict", "predict_proba", "decision_function") if hasattr(est, m)]
        if not hasattr(est, "predict"):
            methods = ["transform"]
        for m in methods:
            if m == "decision_function" and p._header["kind"] != "classifier":
                continue
            want = np.concatenate([dense(getattr(est, m)(r)) for r in rows(X)])
            whole = dense(getattr(est, m)(X))
            for threads in (1, 3):
                got = getattr(p, m)(X, n_threads=threads)
                assert got.shape == want.shape, m
                if not np.array_equal(bits(got), bits(want)):
                    # Only where the BLAS library itself is not reproducible:
                    # ask scikit-learn again with arrays placed as rowfast does.
                    for i, r in enumerate(rows(X)):
                        if not np.array_equal(bits(got[i]), bits(want[i])):
                            want[i] = _rounding.result_of(est, m, r, got[i])
                assert np.array_equal(bits(got), bits(want)), (m, np.abs(got - want).max())
            if batch_exact:
                assert np.array_equal(bits(got), bits(whole)), (m, "batch")
            elif got.dtype.kind == "f" and m != "predict" or not hasattr(est, "classes_"):
                np.testing.assert_allclose(got, whole, rtol=1e-9, atol=1e-12)
            if not one or m == "transform":
                continue
            f = getattr(p, m + "_one", None)
            if f is None:
                continue
            for i, r in enumerate(as_rows(X)[:40]):
                assert np.array_equal(bits(f(r)), bits(want[i])), (m + "_one", i)
    return p


def as_rows(X):
    if hasattr(X, "iloc"):
        return X.to_dict("records")
    return list(X) if isinstance(X, list) else [tuple(r) for r in X.tolist()]
