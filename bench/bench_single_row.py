"""Time and accuracy of one prediction: scikit-learn, ONNX Runtime, rowfast.

Every engine starts from the same Python dict (one row) and returns class
probabilities; rows change on every call. ONNX Runtime is optional
(pip install onnxruntime skl2onnx). Run with OMP_NUM_THREADS=1.

    python bench/bench_single_row.py [--docs FILE.csv] [--json OUT]

--docs takes a CSV without header whose first column is a label and whose
last column is a text, and adds a text-only pipeline on it.
"""

import argparse
import csv
import json
import platform
import statistics
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import rowfast

NUM = [f"n{i}" for i in range(8)]
CAT = [f"c{i}" for i in range(4)]


def table(n, seed):
    """8 numeric, 4 categorical (5 to 1000 values) and one text column of 5 to
    60 words from a 20,000-word Zipf vocabulary."""
    v = np.random.default_rng(99)
    letters = np.array(list("etaoinshrdlucmfwypvbgkjqxz"))
    p = 1 / np.arange(1, 27)
    words = ["".join(v.choice(letters, k, p=p / p.sum())) for k in v.integers(2, 11, 20000)]
    z = 1 / np.arange(1, 20001) ** 1.05
    r = np.random.default_rng(seed)
    d = {}
    for i, c in enumerate(NUM):
        x = r.normal(i, 1 + i, n)
        x[r.random(n) < 0.05] = np.nan
        d[c] = x
    for c, k in zip(CAT, (5, 20, 100, 1000)):
        d[c] = pd.Series([f"cat_{j}" for j in r.integers(0, k, n)], dtype=object)
    ids = [r.choice(20000, k, p=z / z.sum()) for k in r.integers(5, 60, n)]
    d["text"] = pd.Series([" ".join(words[i] for i in t).capitalize() + "." for t in ids], dtype=object)
    X = pd.DataFrame(d)
    s = X["n0"].fillna(0) + X["text"].str.len() / 100 + (X["c0"] == "cat_1")
    return X, (s > s.median()).to_numpy().astype(int)


def features(text, sparse=True):
    parts = [
        ("num", make_pipeline(SimpleImputer(), StandardScaler()), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse), CAT),
    ]
    if text:
        parts.append(("text", TfidfVectorizer(), "text"))
    return ColumnTransformer(parts)


def forest():
    return RandomForestClassifier(100, max_depth=10, random_state=0)


def cases():
    lr = LogisticRegression(max_iter=1000)
    hgb = HistGradientBoostingClassifier(random_state=0)
    every = NUM + CAT + ["text"]
    yield "table + text, logistic regression", make_pipeline(features(True), lr), every
    yield "table + text, random forest", make_pipeline(features(True), forest()), every
    yield "table, logistic regression", make_pipeline(features(False), lr), NUM + CAT
    yield "table, random forest", make_pipeline(features(False), forest()), NUM + CAT
    yield "table, hist gradient boosting", make_pipeline(features(False, False), hgb), NUM + CAT
    yield "numbers, logistic regression", make_pipeline(SimpleImputer(), StandardScaler(), lr), NUM


def timed(f, rows, seconds):
    """Median and 99th percentile, in microseconds, over changing rows."""
    for r in rows[:20]:
        f(r)
    out, end, i = [], time.perf_counter() + seconds, 0
    while time.perf_counter() < end:
        r = rows[i % len(rows)]
        i += 1
        a = time.perf_counter()
        f(r)
        out.append(time.perf_counter() - a)
    return {"median": statistics.median(out) * 1e6, "p99": float(np.quantile(out, 0.99)) * 1e6}


def onnx_engine(est, columns, documents, options=None):
    """(function of a row, function making its inputs, function of the inputs)"""
    try:
        import onnxruntime as ort
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    except ImportError:
        return None
    if documents:
        types = [("doc", StringTensorType([None, 1]))]
    else:
        types = [
            (c, (FloatTensorType if c in NUM else StringTensorType)([None, 1])) for c in columns
        ]
    model = convert_sklearn(
        est, initial_types=types, options={id(est): {"zipmap": False}, **(options or {})}
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    s = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    out = [s.get_outputs()[1].name]

    def feed(row):
        if documents:
            return {"doc": np.array([[row]], dtype=object)}
        return {
            c: np.array([[row[c]]], dtype=np.float32 if c in NUM else object) for c in columns
        }

    return lambda row: s.run(out, feed(row))[0][0], feed, lambda f: s.run(out, f)


def compare(got, want):
    d = np.abs(got - want).max(1)
    return {
        "identical rows": float(np.mean(d == 0)),
        "rows off by > 0.001": float(np.mean(d > 1e-3)),
        "largest error": float(d.max()),
        "labels changed": int((got.argmax(1) != want.argmax(1)).sum()),
        "rows": len(d),
    }


def run(name, est, X, y, T, columns, documents, seconds):
    est.fit(X, y)
    rows = T if documents else T.to_dict("records")
    one = (lambda r: [r]) if documents else (lambda r: pd.DataFrame([r]))
    sk = lambda r: est.predict_proba(one(r))[0]  # noqa: E731
    p = rowfast.compile(est)
    want = np.array([sk(r) for r in rows[:500]])
    res = {"scikit-learn": {**timed(sk, rows, seconds)}}
    engines = {"rowfast": p.predict_proba_one}
    onnx = onnx_engine(est, columns, documents)
    if onnx:
        engines = {"ONNX Runtime": onnx[0], **engines}
        # Its best case: the time to turn a row into arrays is not counted.
        ready = [onnx[1](r) for r in rows]
        res["ONNX, arrays ready"] = timed(onnx[2], ready, seconds)
    for label, f in engines.items():
        got = np.array([f(r) for r in rows[:500]])
        res[label] = {**timed(f, rows, seconds), **compare(got, want)}
    batch = {}
    for label, f in {
        "scikit-learn": est.predict_proba,
        "rowfast": p.predict_proba,
        "rowfast, 4 threads": lambda B: p.predict_proba(B, n_threads=4),
    }.items():
        ts = []
        for _ in range(5):
            a = time.perf_counter()
            f(T)
            ts.append(time.perf_counter() - a)
        batch[label] = min(ts) / len(T) * 1e6
    res["batch, us per row"] = batch
    print(f"\n{name}")
    for label, r in res.items():
        print(f"  {label:18s}", "  ".join(f"{k} {v:.4g}" for k, v in r.items()), flush=True)
    return res


SCRIPTS = {
    "English": "refund order late the card broken price great snake_case v2 2024 don't",
    "French": "café déjà reçu remboursé très élève prix où être commande",
    "Arabic": "مرحبا الطلب تأخر استرداد البطاقة ممتاز سيء السعر",
    "mixed": "café refund 東京 заказ ÉCOLE Straße naïve order 😀 late İstanbul",
}


def scripts():
    """Share of rows whose probability is off by more than 0.001 when the text
    is not English: default conversion, then with a Unicode token pattern."""
    r = np.random.default_rng(0)
    unicode_tokens = {TfidfVectorizer: {"tokenexp": r"[\p{L}\p{N}_]{2,}"}}
    out = {}
    for name, words in SCRIPTS.items():
        words = words.split()
        D = [" ".join(r.choice(words, 8)) for _ in range(600)]
        y = np.array([words[0].lower() in d.lower() for d in D])
        est = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(D, y)
        want = np.array([est.predict_proba([d])[0] for d in D])
        engines = {"rowfast": rowfast.compile(est).predict_proba_one}
        for label, o in {"ONNX": None, "ONNX, Unicode tokens": unicode_tokens}.items():
            onnx = onnx_engine(est, None, True, o)
            if onnx:
                engines[label] = onnx[0]
        out[name] = {k: compare(np.array([f(d) for d in D]), want) for k, f in engines.items()}
        print(f"\n{name} text")
        for k, v in out[name].items():
            print(f"  {k:22s}", "  ".join(f"{a} {b:.4g}" for a, b in v.items()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs")
    ap.add_argument("--json")
    ap.add_argument("--seconds", type=float, default=1.0, help="per engine and pipeline")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    results = {
        "machine": {
            "cpu": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        }
    }
    X, y = table(4000, 0)
    T, _ = table(2000, 5)
    for name, est, columns in cases():
        results[name] = run(name, est, X[columns], y, T[columns], columns, False, a.seconds)
    if a.docs:
        with open(a.docs, newline="", encoding="utf-8") as f:
            data = [(r[0], r[-1]) for r in csv.reader(f)]
        order = np.random.default_rng(0).permutation(len(data))[:22000]
        y = np.array([data[i][0] for i in order])
        D = [data[i][1] for i in order]
        est = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
        name = "real documents, logistic regression"
        results[name] = run(name, est, D[:20000], y[:20000], D[20000:], None, True, a.seconds)
    results["text in other scripts"] = scripts()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
