"""Every supported transformer and its options, alone and combined."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, SelectPercentile, VarianceThreshold, chi2
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, make_pipeline, make_union
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

import rowfast
from helpers import CAT, NUM, check, frame, labels, texts

X, SCORE = frame(np.random.default_rng(0), 300)
T, _ = frame(np.random.default_rng(1), 150)
DOCS = texts(np.random.default_rng(2), 300)
DOCS2 = texts(np.random.default_rng(3), 150) + ["", " ", "É", "a", "\ud800 x", "ΑΣ ΑΣ.", "x" * 300]


@pytest.mark.parametrize(
    "est",
    [
        SimpleImputer(),
        SimpleImputer(strategy="median"),
        SimpleImputer(strategy="most_frequent"),
        SimpleImputer(strategy="constant", fill_value=-7),
        SimpleImputer(strategy="constant"),
        SimpleImputer(add_indicator=True),
        StandardScaler(),
        StandardScaler(with_mean=False),
        StandardScaler(with_std=False),
        StandardScaler(with_mean=False, with_std=False),
        MinMaxScaler(),
        MinMaxScaler((-1, 3), clip=True),
        MaxAbsScaler(),
        MaxAbsScaler(clip=True),
        RobustScaler(),
        RobustScaler(with_centering=False),
        RobustScaler(with_scaling=False),
        FunctionTransformer(),
        make_pipeline(StandardScaler(), SimpleImputer(add_indicator=True), MinMaxScaler()),
        make_pipeline(SimpleImputer(), VarianceThreshold(1.0), StandardScaler()),
        make_union(SimpleImputer(), SimpleImputer(strategy="median"), StandardScaler()),
        FeatureUnion([("a", "passthrough"), ("b", "drop"), ("c", MaxAbsScaler())]),
    ],
    ids=str,
)
def test_numeric(est):
    check(est.fit(X[NUM]), T[NUM], batch_exact=True)
    A, B = X[NUM].to_numpy(), T[NUM].to_numpy()
    check(est.fit(A), B, batch_exact=True)
    check(est.fit(A), np.asfortranarray(B), batch_exact=True)


def test_imputer_marker_and_empty_columns():
    A = X[NUM].fillna(-1).to_numpy()
    B = T[NUM].fillna(-1).to_numpy()
    check(SimpleImputer(missing_values=-1, add_indicator=True).fit(A), B, batch_exact=True)
    A = X[NUM].to_numpy().copy()
    A[:, 1] = np.nan
    check(SimpleImputer().fit(A), T[NUM].to_numpy(), batch_exact=True)
    check(SimpleImputer(keep_empty_features=True).fit(A), T[NUM].to_numpy(), batch_exact=True)


def with_unknown(T):
    T = T.copy()
    T.loc[T.index[::7], "c1"] = "never seen"
    T.loc[T.index[::11], "c3"] = 77
    T.loc[T.index[::13], "c0"] = np.nan
    T.loc[T.index[::17], "c0"] = None
    T["c0"] = T["c0"].astype(object)
    return T


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("drop", [None, "first", "if_binary"])
@pytest.mark.parametrize(
    "opts",
    [
        {"handle_unknown": "error"},
        {"handle_unknown": "ignore"},
        {"handle_unknown": "infrequent_if_exist", "min_frequency": 12},
        {"handle_unknown": "infrequent_if_exist", "max_categories": 3},
        {"handle_unknown": "infrequent_if_exist"},
        {"handle_unknown": "ignore", "max_categories": 4},
        {"handle_unknown": "warn", "max_categories": 4},
    ],
    ids=str,
)
def test_one_hot(opts, drop, sparse):
    est = OneHotEncoder(drop=drop, sparse_output=sparse, **opts)
    try:
        est.fit(X[CAT])
    except ValueError:
        pytest.skip("scikit-learn refuses this combination")
    data = T if opts["handle_unknown"] == "error" else with_unknown(T)
    check(est, data[CAT], batch_exact=True)


@pytest.mark.parametrize(
    "est",
    [
        OrdinalEncoder(),
        OrdinalEncoder(encoded_missing_value=-3),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=3),
        OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=99, encoded_missing_value=98,
            min_frequency=15,
        ),
    ],
    ids=str,
)
def test_ordinal(est):
    est.fit(X[CAT])
    data = with_unknown(T) if est.handle_unknown != "error" else T
    check(est, data[CAT], batch_exact=True)


def test_unknown_category_raises():
    est = OneHotEncoder().fit(X[CAT])
    p = rowfast.compile(est)
    row = T[CAT].iloc[:1].copy()
    row["c1"] = "never seen"
    with pytest.raises(ValueError, match="never seen.*c1"):
        p.transform(row)
    ct = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder()).fit(X[["c3"]])
    with pytest.raises(ValueError, match="unknown category"):
        rowfast.compile(ct).transform(np.array([[1234.0]]))


@pytest.mark.parametrize(
    "imputer",
    [
        SimpleImputer(strategy="most_frequent"),
        SimpleImputer(strategy="constant", fill_value="missing"),
        SimpleImputer(strategy="constant", fill_value="x"),
        SimpleImputer(missing_values="k3", strategy="constant", fill_value="k4"),
        SimpleImputer(missing_values=None, strategy="most_frequent"),
    ],
    ids=str,
)
@pytest.mark.parametrize(
    "encoder",
    [
        OneHotEncoder(handle_unknown="ignore"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=3, drop="first"),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    ],
    ids=str,
)
def test_imputed_categories(imputer, encoder):
    cols = ["c0", "c1", "c2"]
    A, B = X[cols].copy(), with_unknown(T)[cols]
    if imputer.missing_values is None:
        A, B = (d.astype(object).where(d.notna(), None) for d in (A, B))
    if imputer.missing_values == "k3":
        A, B = A.fillna("k3"), B.fillna("k3")
    est = make_pipeline(imputer, encoder).fit(A)
    p = check(est, B, batch_exact=True)
    if imputer.missing_values in (None, "k3"):
        B.iloc[3, 1] = np.nan
        with pytest.raises(ValueError):
            est.transform(B)
        with pytest.raises(ValueError):
            p.transform(B)


def test_encode_numbers_after_a_numeric_step():
    est = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
    )
    A = X[["c3", "n4"]].astype(float).mask(X[["c3", "n4"]] == 3)
    B = with_unknown(T)[["c3", "n4"]].astype(float).mask(T[["c3", "n4"]] == 3)
    check(est.fit(A), B, batch_exact=True)
    est = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    )
    check(est.fit(A), B, batch_exact=True)


@pytest.mark.parametrize("dtype", ["bool", "int", "big", "float", "category", "str"])
def test_category_types(dtype):
    r = np.random.default_rng(5)
    v = r.integers(0, 2 if dtype == "bool" else 6, 200)
    big = 2**60 + v
    s = {
        "bool": pd.Series(v.astype(bool)),
        "int": pd.Series(v),
        "big": pd.Series(big),
        "float": pd.Series(v / 4).mask(v == 5),
        "category": pd.Series(v.astype(str)).astype("category"),
        "str": pd.Series(v.astype(str)).mask(v == 5),
    }[dtype]
    A = pd.DataFrame({"c": s})
    check(OneHotEncoder(handle_unknown="ignore").fit(A[:150]), A, batch_exact=True)
    check(OrdinalEncoder().fit(A), A, batch_exact=True)


@pytest.mark.parametrize("lowercase", [True, False])
@pytest.mark.parametrize("strip_accents", [None, "unicode", "ascii"])
@pytest.mark.parametrize(
    "opts",
    [
        {},
        {"token_pattern": r"(?u)\b\w+\b", "ngram_range": (1, 2)},
        {"ngram_range": (2, 3)},
        {"stop_words": ["the", "déjà", "order"], "ngram_range": (1, 2)},
        {"analyzer": "char", "ngram_range": (1, 3)},
        {"analyzer": "char_wb", "ngram_range": (2, 5)},
        {"max_features": 10, "binary": True},
    ],
    ids=str,
)
def test_text_options(opts, strip_accents, lowercase):
    o = dict(opts, strip_accents=strip_accents, lowercase=lowercase)
    check(CountVectorizer(**o).fit(DOCS), DOCS2, batch_exact=True)
    check(TfidfVectorizer(**o).fit(DOCS), DOCS2, batch_exact=True)


@pytest.mark.parametrize("norm", ["l1", "l2", None])
@pytest.mark.parametrize("use_idf", [True, False])
@pytest.mark.parametrize("sublinear_tf", [True, False])
def test_tfidf_options(norm, use_idf, sublinear_tf):
    o = dict(norm=norm, use_idf=use_idf, sublinear_tf=sublinear_tf)
    check(TfidfVectorizer(**o).fit(DOCS), DOCS2, batch_exact=True)
    check(
        make_pipeline(CountVectorizer(stop_words="english"), TfidfTransformer(**o)).fit(DOCS),
        DOCS2,
        batch_exact=True,
    )


def test_after_text():
    y = labels(np.random.default_rng(0).normal(size=300), 2)
    for step in (
        MaxAbsScaler(),
        MaxAbsScaler(clip=True),
        StandardScaler(with_mean=False),
        RobustScaler(with_centering=False, quantile_range=(0, 100)),
        SelectKBest(chi2, k=7),
        SelectPercentile(chi2, percentile=40),
    ):
        est = make_pipeline(CountVectorizer(), step).fit(DOCS, y)
        check(est, DOCS2, batch_exact=True)
    est = make_union(TfidfVectorizer(), CountVectorizer(analyzer="char")).fit(DOCS)
    check(est, DOCS2, batch_exact=True)


@pytest.mark.parametrize("threshold", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("remainder", ["drop", "passthrough", StandardScaler()], ids=str)
def test_column_transformer(threshold, remainder):
    est = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(), StandardScaler()), NUM[:3]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
            ("text", TfidfVectorizer(), "text"),
            ("chars", CountVectorizer(analyzer="char_wb", ngram_range=(2, 2)), "text"),
            ("none", StandardScaler(), []),
            ("same", "passthrough", ["n1"]),
        ],
        remainder=remainder,
        sparse_threshold=threshold,
    ).fit(X)
    check(est, with_unknown(T), batch_exact=True)
    # Columns are found by name: order and extra columns do not matter.
    p = rowfast.compile(est)
    U = T[list(T.columns)[::-1]].assign(extra=1)
    np.testing.assert_array_equal(p.transform(U), p.transform(T))


def test_nested_column_transformer_by_position():
    A, B = X[NUM].to_numpy(), T[NUM].to_numpy()
    inner = ColumnTransformer(
        [("a", SimpleImputer(), [0, 2]), ("b", MinMaxScaler(), slice(3, 5))],
        remainder="passthrough",
    )
    outer = ColumnTransformer([("x", StandardScaler(), [1, 0]), ("y", RobustScaler(), [-1])])
    check(make_pipeline(inner, outer).fit(A), B, batch_exact=True)
