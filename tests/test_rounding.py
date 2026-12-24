"""Both ways of rounding sums of products, whichever this machine uses."""

from fractions import Fraction

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

import rowfast
from rowfast import _core, _rounding
from helpers import bits, labels, texts


def exact_sum(a, b, fused):
    s = 0.0
    for x, y in zip(a.tolist(), b.tolist()):
        # float(Fraction) rounds once, to the nearest double.
        s = float(Fraction(x) * Fraction(y) + Fraction(s)) if fused else s + x * y
    return s


def test_dot():
    r = np.random.default_rng(0)
    differ = 0
    for _ in range(50):
        a, b = r.normal(size=(2, 30))
        got = [_core.dot(a, b, f) for f in (False, True)]
        assert got == [exact_sum(a, b, f) for f in (False, True)]
        differ += got[0] != got[1]
    assert differ > 10


def test_detection_gives_an_answer():
    for k in (1, 2, 3, 7, 8, 100):
        assert _rounding.sparse_product_is_fused(k, 2) in (True, False)
    assert _rounding.sparse_product_is_fused(1, 1) in (True, False)
    assert _rounding.norm_is_fused() in (True, False)
    assert _rounding.boosting_is_fused() in (True, False)
    with pytest.raises(rowfast.UnsupportedStepError, match="rounds"):
        _rounding._decide("something", [(1.0, lambda fused: 2.0)])


@pytest.mark.parametrize("fused", [False, True])
def test_both_roundings(fused, monkeypatch):
    monkeypatch.setattr(_rounding, "sparse_product_is_fused", lambda k, ndim: fused)
    monkeypatch.setattr(_rounding, "norm_is_fused", lambda: fused)
    monkeypatch.setattr(_rounding, "boosting_is_fused", lambda: fused)
    r = np.random.default_rng(0)
    docs = texts(r, 200)
    score = r.normal(size=200)

    vec = TfidfVectorizer().fit(docs)
    raw = TfidfVectorizer(norm=None, vocabulary=vec.vocabulary_).fit(docs).transform(docs)
    norm = np.zeros(raw.shape)
    for i in range(len(docs)):
        v = raw[[i]].toarray()[0]
        n = np.sqrt(exact_sum(v[v != 0], v[v != 0], fused))
        norm[i] = v / n if n else v
    p = rowfast.compile(vec)
    assert np.array_equal(bits(p.transform(docs)), bits(norm))

    # The same rows, already transformed, as input of the model.
    ident = ColumnTransformer([("all", "passthrough", slice(0, None))], sparse_threshold=0.0)
    for model, y in (
        (LogisticRegression(max_iter=300), labels(score, 4)),
        (LogisticRegression(max_iter=300), labels(score, 2)),
        (Ridge(), score),
    ):
        est = make_pipeline(TfidfVectorizer(), model).fit(docs, y)
        coef = np.atleast_2d(est[-1].coef_)
        want = np.array(
            [[exact_sum(x[x != 0], c[x != 0], fused) for c in coef] for x in norm]
        ) + est[-1].intercept_
        q = rowfast.compile(est)
        f = q.predict if isinstance(model, Ridge) else q.decision_function
        assert np.array_equal(bits(f(docs).reshape(want.shape)), bits(want))

    A = r.normal(size=(200, 4))
    m = GradientBoostingRegressor(n_estimators=15, random_state=0).fit(A, score)
    leaves = np.array([t.tree_.predict(np.float32(A))[:, 0] for t in m.estimators_[:, 0]]).T
    # The initial value counts as a first product, 1 * value.
    rates = np.r_[1.0, np.full(15, m.learning_rate)]
    start = m._raw_predict_init(np.float32(A[:1]))[0, 0]
    want = [exact_sum(rates, np.r_[start, v], fused) for v in leaves]
    assert np.array_equal(bits(rowfast.compile(make_pipeline(ident, m).fit(A, score)).predict(A)), bits(want))
