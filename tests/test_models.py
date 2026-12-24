"""Every supported model on dense and sparse features."""

import numpy as np
import pytest
from sklearn import ensemble as en
from sklearn import linear_model as lm
from sklearn import tree
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR

from helpers import CAT, NUM, check, frame, labels

X, SCORE = frame(np.random.default_rng(10), 400)
T, _ = frame(np.random.default_rng(11), 60)
S = 0  # random_state


def dense():
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(), StandardScaler()), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ]
    )


def ordinal():
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer([("cat", enc, CAT)], remainder="passthrough")


def sparse():
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(), StandardScaler()), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
            ("text", TfidfVectorizer(), "text"),
        ],
        sparse_threshold=1.0,
    )


LINEAR_CLASSIFIERS = [
    lm.LogisticRegression(max_iter=300),
    lm.LogisticRegression(C=100, max_iter=300, fit_intercept=False),
    lm.LogisticRegressionCV(cv=3, Cs=2, max_iter=300, use_legacy_attributes=False, scoring="accuracy"),
    lm.SGDClassifier(loss="log_loss", random_state=S),
    lm.SGDClassifier(loss="modified_huber", random_state=S),
    lm.SGDClassifier(random_state=S),
    lm.RidgeClassifier(),
    LinearSVC(),
]
TREE_CLASSIFIERS = [
    tree.DecisionTreeClassifier(random_state=S),
    tree.ExtraTreeClassifier(random_state=S),
    en.RandomForestClassifier(30, random_state=S),
    en.RandomForestClassifier(20, max_leaf_nodes=17, random_state=S),
    en.ExtraTreesClassifier(30, max_depth=6, random_state=S),
    en.GradientBoostingClassifier(n_estimators=25, random_state=S),
    en.GradientBoostingClassifier(n_estimators=10, init="zero", learning_rate=0.37, random_state=S),
]
LINEAR_REGRESSORS = [
    lm.LinearRegression(),
    lm.LinearRegression(fit_intercept=False),
    lm.Ridge(),
    lm.RidgeCV(),
    lm.Lasso(0.01),
    lm.LassoCV(cv=3),
    lm.ElasticNet(0.01),
    lm.ElasticNetCV(cv=3),
    lm.SGDRegressor(random_state=S),
    lm.HuberRegressor(max_iter=1000),
    LinearSVR(),
]
TREE_REGRESSORS = [
    tree.DecisionTreeRegressor(random_state=S),
    tree.ExtraTreeRegressor(random_state=S),
    en.RandomForestRegressor(30, random_state=S),
    en.ExtraTreesRegressor(30, random_state=S),
    en.GradientBoostingRegressor(n_estimators=25, random_state=S),
    en.GradientBoostingRegressor(n_estimators=10, loss="huber", random_state=S),
]
HIST_CLASSIFIERS = [
    en.HistGradientBoostingClassifier(max_iter=30, random_state=S),
    en.HistGradientBoostingClassifier(max_iter=10, max_depth=2, random_state=S),
]
HIST_REGRESSORS = [
    en.HistGradientBoostingRegressor(max_iter=30, random_state=S),
    en.HistGradientBoostingRegressor(max_iter=20, loss="poisson", random_state=S),
    en.HistGradientBoostingRegressor(max_iter=20, loss="quantile", quantile=0.8, random_state=S),
]

# 11 classes: NumPy sums more than 8 numbers in a different order.
CLASSES = {"two": 2, "text labels": ["no", "yes", "peut-être"], "eleven": 11}


def target(kind):
    c = CLASSES[kind]
    return labels(SCORE, len(c), c) if isinstance(c, list) else labels(SCORE, c)


@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("model", LINEAR_CLASSIFIERS, ids=str)
@pytest.mark.filterwarnings("ignore")
def test_linear_classifiers(model, kind):
    y = target(kind)
    check(make_pipeline(sparse(), model).fit(X, y), T, batch_exact=True)
    check(make_pipeline(dense(), model).fit(X, y), T)


@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("model", TREE_CLASSIFIERS, ids=str)
def test_tree_classifiers(model, kind):
    y = target(kind)
    check(make_pipeline(sparse(), model).fit(X, y), T, batch_exact=True)
    check(make_pipeline(dense(), model).fit(X, y), T, batch_exact=True)


def test_exponential_loss():
    m = en.GradientBoostingClassifier(n_estimators=25, loss="exponential", random_state=S)
    check(make_pipeline(sparse(), m).fit(X, target("two")), T, batch_exact=True)


@pytest.mark.parametrize("model", LINEAR_REGRESSORS, ids=str)
@pytest.mark.filterwarnings("ignore")
def test_linear_regressors(model):
    check(make_pipeline(dense(), model).fit(X, SCORE), T)
    check(make_pipeline(sparse(), model).fit(X, SCORE), T, batch_exact=True)


@pytest.mark.parametrize("model", TREE_REGRESSORS, ids=str)
def test_tree_regressors(model):
    y = np.abs(SCORE)
    check(make_pipeline(sparse(), model).fit(X, y), T, batch_exact=True)
    check(make_pipeline(dense(), model).fit(X, y), T, batch_exact=True)


@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("model", HIST_CLASSIFIERS, ids=str)
def test_hist_classifiers(model, kind):
    A, B = X.drop(columns="text"), T.drop(columns="text")
    # With 8 classes or more, scikit-learn itself sums the probabilities of a
    # batch in another order than those of a single row.
    same = kind != "eleven"
    check(make_pipeline(dense(), model).fit(A, target(kind)), B, batch_exact=same)
    check(make_pipeline(ordinal(), model).fit(A, target(kind)), B, batch_exact=same)


@pytest.mark.parametrize("model", HIST_REGRESSORS, ids=str)
def test_hist_regressors(model):
    A, B = X.drop(columns="text"), T.drop(columns="text")
    check(make_pipeline(ordinal(), model).fit(A, np.abs(SCORE)), B, batch_exact=True)


@pytest.mark.parametrize(
    "model",
    [m for m in TREE_CLASSIFIERS if "Gradient" not in str(m)] + HIST_CLASSIFIERS,
    ids=str,
)
def test_missing_values_reach_the_trees(model):
    for y in (target("two"), target("text labels")):
        est = make_pipeline(ordinal(), model).fit(X.drop(columns="text"), y)
        check(est, T.drop(columns="text"), batch_exact=True)
        # NaN seen only when predicting.
        check(model.fit(X[NUM].fillna(0), y), T[NUM], batch_exact=True)


def test_thresholds_hit_exactly():
    # Values equal to a split threshold, and float32 rounding of the input.
    r = np.random.default_rng(0)
    A = r.integers(0, 20, (300, 4)) / 10
    y = labels(A.sum(1), 3)
    for m in (en.RandomForestClassifier(20, random_state=S), en.HistGradientBoostingClassifier()):
        m.fit(A, y)
        t = [e.tree_.threshold[e.tree_.feature >= 0] for e in getattr(m, "estimators_", [])]
        t = np.concatenate(t) if t else np.unique(A)
        B = r.choice(np.concatenate([t, np.nextafter(t, 9), np.nextafter(t, -9)]), (300, 4))
        check(m, B, batch_exact=True)
        check(m, np.float64(np.float32(B)), batch_exact=True)
