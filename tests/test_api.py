"""Input forms, errors, persistence and refusals."""

import copy
import io
import json
import pickle
import subprocess
import sys
import threading
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import rowfast
from helpers import CAT, NUM, as_rows, bits, check, frame, labels

X, SCORE = frame(np.random.default_rng(20), 300)
T, _ = frame(np.random.default_rng(21), 200)
Y = labels(SCORE, 3, ["no", "maybe", "yes"])


def pipeline(model=None):
    return make_pipeline(
        ColumnTransformer(
            [
                ("num", make_pipeline(SimpleImputer(), StandardScaler()), NUM),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                ("text", TfidfVectorizer(), "text"),
            ]
        ),
        LogisticRegression(max_iter=300) if model is None else model,
    )


@pytest.fixture(scope="module")
def est():
    return pipeline().fit(X, Y)


@pytest.fixture(scope="module")
def p(est):
    return rowfast.compile(est, check=T.iloc[:20])


def test_row_forms(p):
    want = p.predict_proba(T)
    for i, row in enumerate(as_rows(T)[:30]):
        for r in (row, tuple(row.values()), list(row.values()), T.iloc[i].to_numpy()):
            assert p.predict_proba_one(r) == want[i].tolist()
        assert p.predict_one(row) == p.predict(T.iloc[[i]])[0]
        numpy_row = {k: np.asarray(v)[()] if k in NUM + ["c3"] else v for k, v in row.items()}
        assert p.predict_proba_one(numpy_row) == want[i].tolist()
    assert isinstance(p.predict_one(row), str)
    assert isinstance(p.predict_proba_one(row)[0], float)


def test_none_means_missing_in_a_row(p):
    row = as_rows(T)[0]
    a = {**row, "n0": None, "c1": None}
    b = {**row, "n0": np.nan, "c1": np.nan}
    assert p.predict_proba_one(a) == p.predict_proba_one(b)


def test_small_and_large_frames_agree(p):
    want = p.predict_proba(T)
    got = np.concatenate([p.predict_proba(T.iloc[i : i + 5]) for i in range(0, len(T), 5)])
    assert np.array_equal(bits(got), bits(want))
    assert p.predict_proba(T.iloc[:0]).shape == (0, 3)
    assert p.predict(T.iloc[:0]).shape == (0,)


def test_pandas_types(p):
    want = p.predict_proba(T)
    U = T.convert_dtypes(convert_floating=True)
    assert U["n0"].dtype.name == "Float64"
    got = p.predict_proba(U.assign(**{c: T[c] for c in ("c1", "c2")}))
    assert np.array_equal(bits(got), bits(want))
    small = p.predict_proba(U.assign(**{c: T[c] for c in ("c1", "c2")}).iloc[:3])
    assert np.array_equal(bits(small), bits(want[:3]))
    U = T.assign(**{c: T[c].astype("category") for c in ("c0", "c1", "c2")})
    assert np.array_equal(bits(p.predict_proba(U)), bits(want))


def test_errors(p):
    row = as_rows(T)[0]
    with pytest.raises(KeyError, match="columns are missing: c1"):
        p.predict_one({k: v for k, v in row.items() if k != "c1"})
    with pytest.raises(ValueError, match="columns are missing"):
        p.predict(T.drop(columns="c1"))
    with pytest.raises(ValueError, match="9 values"):
        p.predict_one(list(row.values())[:-1])
    with pytest.raises(TypeError):
        p.predict_one({**row, "n0": "abc"})
    with pytest.raises(TypeError, match="c1"):
        p.predict_one({**row, "c1": [1]})
    with pytest.raises(ValueError, match="invalid document"):
        p.predict_one({**row, "text": float("nan")})
    with pytest.raises(TypeError, match="text"):
        p.predict_one({**row, "text": b"bytes"})
    with pytest.raises(TypeError):
        p.predict_one("a string")
    with pytest.raises(ValueError, match="infinity"):
        p.predict_one({**row, "n0": np.inf})
    U = T.copy()
    U.loc[U.index[150], "n1"] = -np.inf
    for threads in (1, 4):
        with pytest.raises(ValueError, match="infinity"):
            p.predict(U, n_threads=threads)
    p.predict_one(row)  # still usable


def test_nonfinite_input_is_rejected_like_scikit_learn():
    A, B = X[NUM].fillna(0).to_numpy(), T[NUM].fillna(0).to_numpy()[:1].copy()
    y = (SCORE > 1).astype(int)
    for m in (
        LogisticRegression(max_iter=300),
        RandomForestClassifier(5, random_state=0),
        GradientBoostingClassifier(n_estimators=3),
        HistGradientBoostingClassifier(max_iter=3),
    ):
        m.fit(A, y)
        q = rowfast.compile(m)
        for bad in (np.nan, np.inf, -np.inf, 1e300):
            B[0, 2] = bad
            try:
                want = m.predict_proba(B)
            except ValueError:
                with pytest.raises(ValueError, match="contains"):
                    q.predict_proba(B)
            else:
                assert np.array_equal(bits(q.predict_proba(B)), bits(want))


def test_documents():
    docs, y = list(X["text"]), SCORE > 1
    est = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(docs, y)
    q = check(est, list(T["text"]), batch_exact=True)
    assert q.predict_one("refund café") in (True, False)
    with pytest.raises(ValueError, match="string object received"):
        q.predict("refund")
    assert np.array_equal(q.predict_proba(T["text"]), q.predict_proba(list(T["text"])))


def test_save_and_load(p, tmp_path):
    f = tmp_path / "m.rowfast"
    want = p.predict_proba(T)
    p.save(f)
    for q in (rowfast.load(f), pickle.loads(pickle.dumps(p)), copy.deepcopy(p)):
        assert np.array_equal(bits(q.predict_proba(T)), bits(want))
        assert list(q.classes_) == list(p.classes_)
        assert list(q.predict(T)) == list(p.predict(T))
    code = (
        "import sys, rowfast\n"
        f"p = rowfast.load({str(f)!r})\n"
        "print(p.predict_proba_one(eval(sys.argv[1], {'nan': float('nan')})))\n"
        "assert 'sklearn' not in sys.modules and 'scipy' not in sys.modules\n"
    )
    row = {k: getattr(v, "item", lambda: v)() for k, v in as_rows(T)[3].items()}
    out = subprocess.run([sys.executable, "-c", code, repr(row)], capture_output=True, text=True)
    assert out.stdout.strip() == str(want[3].tolist()), out.stderr


def test_save_encoded_numbers_and_unknown_values(tmp_path):
    from sklearn.preprocessing import OrdinalEncoder

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    est = make_pipeline(SimpleImputer(strategy="most_frequent"), enc).fit(X[["c3", "n4"]])
    q = rowfast.compile(est)
    q.save(tmp_path / "m")
    B = T[["c3", "n4"]] * 3
    assert np.array_equal(bits(rowfast.load(tmp_path / "m").transform(B)), bits(est.transform(B)))


def test_damaged_files_are_refused_or_harmless(tmp_path):
    est = pipeline(RandomForestClassifier(3, max_depth=4, random_state=0)).fit(X, Y)
    f = tmp_path / "m"
    rowfast.compile(est).save(f)
    with np.load(f) as z:
        arrays = dict(z)
    r = np.random.default_rng(0)
    refused = 0
    for _ in range(300):
        bad = {k: v.copy() for k, v in arrays.items()}
        if r.random() < 0.7:
            k = r.choice([k for k in bad if k != "program" and bad[k].size])
            j = r.integers(bad[k].size)
            bad[k].flat[j] = r.choice([-5, -1, 0, 1, 10**6, 2**31 - 1])
        else:
            doc = json.loads(bad["program"].tobytes())
            args = r.choice(np.array([a for _, a in doc["calls"]], dtype=object))
            ints = [i for i, v in enumerate(args) if type(v) is int]
            if ints:
                args[r.choice(ints)] = int(r.choice([-3, 0, 1, 7, 2**20]))
            bad["program"] = np.frombuffer(json.dumps(doc).encode(), dtype=np.uint8)
        buf = io.BytesIO()
        np.savez(buf, **bad)
        buf.seek(0)
        try:
            rowfast.load(buf).predict_proba(T.iloc[:5])
        except (ValueError, TypeError):
            refused += 1
    assert refused > 50
    (tmp_path / "x").write_bytes(b"not a model")
    with pytest.raises(ValueError):
        rowfast.load(tmp_path / "x")
    with zipfile.ZipFile(tmp_path / "y", "w") as z:
        z.writestr("other.npy", b"")
    with pytest.raises(ValueError):
        rowfast.load(tmp_path / "y")


def test_threads_share_a_predictor(p):
    want = p.predict_proba(T).tolist()
    rows, bad = as_rows(T), []

    def work():
        for _ in range(20):
            for i, r in enumerate(rows):
                if p.predict_proba_one(r) != want[i]:
                    bad.append(i)

    ts = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not bad


class Custom(StandardScaler):
    def transform(self, X):
        return super().transform(X) + 1


@pytest.mark.parametrize(
    "est, match",
    [
        (make_pipeline(PCA(2), LogisticRegression()), "PCA"),
        (make_pipeline(Custom(), LogisticRegression()), "Custom"),
        (make_pipeline(FunctionTransformer(np.log1p), LogisticRegression()), "identity"),
        (make_pipeline(StandardScaler(), HistGradientBoostingClassifier(categorical_features=[0])),
         "categorical"),
    ],
    ids=str,
)
def test_refusals(est, match):
    A = np.abs(X[NUM].fillna(0).to_numpy())
    A[:, 0] = X["c3"]
    est.fit(A, SCORE > 1)
    with pytest.raises(rowfast.UnsupportedStepError, match=match):
        rowfast.compile(est)


@pytest.mark.parametrize(
    "vec, match",
    [
        (CountVectorizer(tokenizer=str.split, token_pattern=None), "tokenizer"),
        (CountVectorizer(token_pattern=r"[a-z]+"), "token_pattern"),
        (CountVectorizer(preprocessor=str.upper), "preprocessor"),
        (CountVectorizer(analyzer=str.split), "analyzer"),
        (TfidfVectorizer(dtype=np.float32), "dtype"),
    ],
    ids=str,
)
def test_text_refusals(vec, match):
    est = make_pipeline(vec, LogisticRegression()).fit(list(X["text"]), SCORE > 1)
    with pytest.raises(rowfast.UnsupportedStepError, match=match):
        rowfast.compile(est)


def test_float32_model_is_refused():
    A = X[NUM].fillna(0).to_numpy(np.float32)
    with pytest.raises(rowfast.UnsupportedStepError, match="float32"):
        rowfast.compile(LinearRegression().fit(A, SCORE.astype(np.float32)))


def test_check_catches_a_difference(est, monkeypatch):
    monkeypatch.setattr(
        type(est[-1]), "intercept_", property(lambda s: s.__dict__["_i"], lambda s, v: None),
        raising=False,
    )
    m = copy.deepcopy(est)
    m[-1].__dict__["_i"] = np.array([1.0, 2.0, 3.0])
    q = rowfast.compile(m)
    from rowfast._compile import verify

    m[-1].__dict__["_i"] = np.array([1.0, 2.0, 3.0 + 1e-12])
    with pytest.raises(RuntimeError, match="differs from scikit-learn"):
        verify(q, m, T.iloc[:3])


def test_feature_names_do_not_need_to_be_strings():
    est = StandardScaler().fit(X[NUM].to_numpy())
    q = rowfast.compile(est)
    assert q.feature_names_in_ == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="4 features"):
        q.transform(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="2D"):
        q.transform(np.zeros(5))
    q.transform(pd.DataFrame(np.zeros((2, 5))))
