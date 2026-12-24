"""Randomly assembled pipelines on random tables.

ROWFAST_RANDOM sets how many pipelines are tried (default 40), ROWFAST_SEED
where the sequence starts.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble as en
from sklearn import linear_model as lm
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from helpers import check, labels, texts

COUNT = int(os.environ.get("ROWFAST_RANDOM", 40))
SEED = int(os.environ.get("ROWFAST_SEED", 0))


class Dice:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def pick(self, *options):
        return options[self.r.integers(len(options))]

    def coin(self, p=0.5):
        return bool(self.r.random() < p)


def random_text(d):
    """Any code points, mostly from a few busy blocks."""
    r = d.r
    lo, hi = d.pick((32, 127), (0, 0x250), (0x370, 0x530), (0x590, 0xE00), (0, 0x3100), (0, 0x110000))
    cps = r.integers(lo, hi, r.integers(0, 60))
    cps[r.random(len(cps)) < 0.2] = 32
    return "".join(map(chr, cps))


def table(d, n_num, n_cat, cats, n):
    r = d.r
    out = {}
    for i in range(n_num):
        x = r.normal(r.normal() * 10, 10.0 ** r.integers(-4, 5), n)
        if d.coin():
            x = np.round(x, 1)
        if d.coin(0.7):
            x[r.random(n) < 0.15] = np.nan
        out[f"num {i}"] = x
    for i in range(n_cat):
        v = pd.Series(r.choice(cats[i], n), dtype=object)
        out[f"cat {i}"] = v.mask(r.random(n) < 0.1) if isinstance(v[0], str) else v.astype(int)
    out["doc"] = pd.Series(
        [random_text(d) if d.coin(0.3) else t for t in texts(r, n)], dtype=object
    )
    return pd.DataFrame(out)


def numeric(d):
    steps = [
        SimpleImputer(strategy=d.pick("mean", "median", "most_frequent"), add_indicator=d.coin(0.3))
    ]
    scalers = [StandardScaler(), RobustScaler(), MinMaxScaler(clip=d.coin()), MaxAbsScaler()]
    for _ in range(d.r.integers(0, 3)):
        steps.insert(d.r.integers(0, len(steps) + 1), d.pick(*scalers))
    return make_pipeline(*steps)


def categorical(d):
    rare = {} if d.coin() else d.pick({"min_frequency": 10}, {"max_categories": 3})
    if d.coin(0.6):
        enc = OneHotEncoder(
            handle_unknown=d.pick("ignore", "infrequent_if_exist"),
            drop=d.pick(None, None, "if_binary"),
            sparse_output=d.coin(0.7),
            **rare,
        )
    else:
        enc = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2, **rare
        )
    if d.coin(0.3):
        return make_pipeline(SimpleImputer(strategy="most_frequent"), enc)
    return enc


def text(d):
    lo = int(d.r.integers(1, 3))
    opts = dict(
        ngram_range=(lo, lo + int(d.r.integers(0, 2))),
        analyzer=d.pick("word", "word", "char", "char_wb"),
        lowercase=d.coin(0.7),
        strip_accents=d.pick(None, None, "unicode", "ascii"),
        binary=d.coin(0.3),
        max_features=d.pick(None, 50),
    )
    if d.coin(0.7):
        opts.update(sublinear_tf=d.coin(), norm=d.pick("l1", "l2", None), use_idf=d.coin(0.7))
        return TfidfVectorizer(**opts)
    return CountVectorizer(**opts)


def model(d):
    s = int(d.r.integers(1000))
    return d.pick(
        lm.LogisticRegression(max_iter=50),
        lm.SGDClassifier(loss=d.pick("log_loss", "modified_huber", "hinge"), max_iter=10, random_state=s),
        en.RandomForestClassifier(8, max_depth=d.pick(None, 4), random_state=s),
        en.ExtraTreesClassifier(8, random_state=s),
        en.GradientBoostingClassifier(n_estimators=6, random_state=s),
        en.HistGradientBoostingClassifier(max_iter=6, min_samples_leaf=5, random_state=s),
    )


@pytest.mark.parametrize("seed", range(SEED, SEED + COUNT))
def test_random_pipeline(seed):
    d = Dice(seed)
    n_num, n_cat = int(d.r.integers(1, 6)), int(d.r.integers(1, 4))
    cats = [
        d.pick(
            np.array([f"v{j}" for j in range(d.r.integers(2, 15))], dtype=object),
            np.arange(d.r.integers(2, 9)).astype(object),
            np.array(["é", "É", "", " ", "東"], dtype=object),
        )
        for _ in range(n_cat)
    ]
    X = table(d, n_num, n_cat, cats, 200)
    more = [np.append(c, "new") if isinstance(c[0], str) else np.append(c, 99) for c in cats]
    T = table(d, n_num, n_cat, more, 40)
    num = [c for c in X if c.startswith("num")]
    # One encoder per column: scikit-learn wants one dtype for most_frequent.
    parts = [("num", numeric(d), num)]
    parts += [(c, categorical(d), [c]) for c in X if c.startswith("cat")]
    m = model(d)
    dense = isinstance(m, en.HistGradientBoostingClassifier)
    if d.coin(0.7):
        parts.append(("doc", text(d), "doc"))
    d.r.shuffle(parts)
    steps = [ColumnTransformer(parts, sparse_threshold=0.0 if dense else d.pick(0.0, 0.3, 1.0))]
    if d.coin(0.2):
        steps.append(SelectKBest(f_classif, k=3))
    steps.append(m)
    y = labels(d.r.normal(size=200) + np.nan_to_num(X[num[0]]), int(d.r.integers(2, 5)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = make_pipeline(*steps).fit(X, y)
    sparse = steps[0].sparse_output_
    linear = isinstance(m, (lm.LogisticRegression, lm.SGDClassifier))
    check(est, T, batch_exact=sparse or not linear)
