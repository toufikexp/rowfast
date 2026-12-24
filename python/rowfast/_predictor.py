"""The compiled predictor: input handling, batches, saving and loading."""

import json
import unicodedata
import warnings
import zipfile

import numpy as np

from . import _core

_FORMAT = 1


class UnsupportedStepError(NotImplementedError):
    """A pipeline step that cannot be reproduced exactly."""


def _strip_unicode(s):
    normalized = unicodedata.normalize("NFKD", s)
    return "".join([c for c in normalized if not unicodedata.combining(c)])


def _strip_ascii(s):
    return unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("ASCII")


_STRIP = {None: None, "unicode": _strip_unicode, "ascii": _strip_ascii}

# Calls a saved program may contain, all of them bounds-checked in _core.
_CALLS = frozenset(
    "num_slot cat_slot text_slot gather impute indicator center_scale scale_shift select "
    "encode onehot ordinal count tfidf scale_sparse select_sparse stack linear forest "
    "finish_model finish_features".split()
)


class Predictor:
    """A compiled pipeline. Create one with :func:`compile` or :func:`load`.

    ``predict``, ``predict_proba`` and ``decision_function`` take the same
    input as the pipeline. The ``*_one`` methods take a single row as a dict
    keyed by column name, or a tuple or list in column order (for pipelines
    that start with a text vectorizer: a string), and return plain Python
    values. Instances are immutable and may be shared between threads.
    """

    def __init__(self, header, calls):
        self._header = header
        self._calls = calls
        core = _core.Core()
        core.set_columns(list(header["columns"]), header["documents"])
        for name, args in calls:
            if name not in _CALLS:
                raise ValueError(f"invalid program: unknown operation {name!r}")
            if name == "text_slot":
                args = [*args[:2], _STRIP[args[2]]]
            getattr(core, name)(*args)
        self.classes_ = None
        if header["classes"] is not None:
            self.classes_ = np.asarray(header["classes"], dtype=header["classes_dtype"])
            core.set_classes(list(header["classes"]))
        if header["scipy_expit"]:
            try:
                from scipy.special import expit
            except ImportError:
                warnings.warn(
                    "this model was compiled with a SciPy build that has its own exp "
                    "function; without SciPy the last digit of probabilities may differ",
                    stacklevel=3,
                )
            else:
                core.use_scipy_expit(expit)
        self._core = core
        self._num = [a[0] for n, a in calls if n == "num_slot"]
        self._cat = [a[0] for n, a in calls if n == "cat_slot"]
        self._text = [a[0] for n, a in calls if n == "text_slot"]
        self._used = {*self._num, *self._cat, *self._text}
        kind = header["kind"]
        # Bound directly: a wrapper would cost as much as a small model.
        if kind != "features":
            self.predict_one = core.predict_one
        if kind == "classifier":
            self.decision_function_one = core.decision_one
        if header["proba"]:
            self.predict_proba_one = core.proba_one

    # Input ---------------------------------------------------------------

    @property
    def feature_names_in_(self):
        """Input columns, in the order expected from a tuple or list."""
        return list(self._header["columns"])

    def _columns(self, X):
        """Return (number of rows, function from column index to array)."""
        names = self._header["columns"]
        if self._header["documents"]:
            if isinstance(X, str):
                raise ValueError(
                    "Iterable over raw text documents expected, string object received."
                )
            docs = list(X)
            return len(docs), lambda c: docs
        if hasattr(X, "columns") and hasattr(X, "iloc"):
            if self._header["named"]:
                missing = {names[c] for c in self._used if names[c] not in X.columns}
                if missing:
                    raise ValueError(f"columns are missing: {missing}")
                return len(X), lambda c: X[names[c]]
            get = lambda c: X.iloc[:, c]  # noqa: E731
            shape = X.shape
        else:
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError(f"Expected 2D array, got {X.ndim}D array instead")
            get = lambda c: X[:, c]  # noqa: E731
            shape = X.shape
        if shape[1] != len(names):
            raise ValueError(
                f"X has {shape[1]} features, but the pipeline is expecting "
                f"{len(names)} features as input"
            )
        return shape[0], get

    def _small_frame(self, X):
        """Like _columns, reading a small data frame in one go.

        Taking columns out of a data frame one by one costs far more than
        predicting a few rows.
        """
        values = X.to_numpy(dtype=object)
        place = range(len(self._header["columns"]))
        if self._header["named"]:
            place = [
                X.columns.get_loc(name) if c in self._used else None
                for c, name in enumerate(self._header["columns"])
            ]
        num = np.empty((len(X), len(self._num)))
        for j, c in enumerate(self._num):
            num[:, j] = values[:, place[c]]
        return num, lambda c: values[:, place[c]].tolist()

    def _batch(self, X, what, n_threads):
        n, get = self._columns(X)
        if n <= 64 and hasattr(X, "iloc") and not self._header["documents"]:
            try:
                num, col = self._small_frame(X)
                cats = [col(c) for c in self._cat]
                texts = [col(c) for c in self._text]
            except (TypeError, ValueError, KeyError):
                pass  # pd.NA, repeated names: column by column below
            else:
                return self._core.batch(num, cats, texts, n, what, int(n_threads))
        num = np.empty((n, len(self._num)))
        for j, c in enumerate(self._num):
            col = get(c)
            if hasattr(col, "to_numpy"):
                num[:, j] = col.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                num[:, j] = col
        cache = {}

        def values(c):
            if c not in cache:
                cache[c] = get(c)
                if not isinstance(cache[c], list):
                    cache[c] = np.asarray(cache[c]).tolist()
            return cache[c]

        cats = [values(c) for c in self._cat]
        texts = [values(c) for c in self._text]
        return self._core.batch(num, cats, texts, n, what, int(n_threads))

    # Prediction ------------------------------------------------------------

    def _need(self, ok, name):
        if not ok:
            raise AttributeError(f"the compiled pipeline has no {name}")

    def predict(self, X, *, n_threads=1):
        """Predict values or class labels for a batch."""
        self._need(self._header["kind"] != "features", "predict")
        out = self._batch(X, 2, n_threads)[:, 0]
        return out if self.classes_ is None else self.classes_[out.astype(np.intp)]

    def predict_proba(self, X, *, n_threads=1):
        """Class probabilities for a batch, one column per class."""
        self._need(self._header["proba"], "predict_proba")
        return self._batch(X, 1, n_threads)

    def decision_function(self, X, *, n_threads=1):
        """Raw scores of a classifier for a batch."""
        self._need(self._header["kind"] == "classifier", "decision_function")
        out = self._batch(X, 0, n_threads)
        return out[:, 0] if out.shape[1] == 1 else out

    def transform(self, X, *, n_threads=1):
        """Dense output of a pipeline that ends with a transformer."""
        self._need(self._header["kind"] == "features", "transform")
        return self._batch(X, 3, n_threads)

    # Persistence -------------------------------------------------------------

    def save(self, path):
        """Write the predictor to a path or binary file that :func:`load` reads.

        The file holds arrays and JSON, no pickles, and loading it needs
        neither scikit-learn nor the original pipeline.
        """
        arrays = {}

        def pack(v):
            if isinstance(v, np.ndarray):
                key = f"a{len(arrays)}"
                arrays[key] = v
                return {"array": key}
            if isinstance(v, (list, tuple)):
                return [pack(x) for x in v]
            if isinstance(v, float) and not np.isfinite(v):
                return {"float": repr(v)}
            return v

        doc = {
            "format": _FORMAT,
            "header": self._header,
            "calls": [[n, pack(a)] for n, a in self._calls],
        }
        arrays["program"] = np.frombuffer(json.dumps(doc).encode(), dtype=np.uint8)
        if hasattr(path, "write"):
            np.savez_compressed(path, **arrays)
        else:
            with open(path, "wb") as f:
                np.savez_compressed(f, **arrays)

    def __getstate__(self):
        return {"header": self._header, "calls": self._calls}

    def __setstate__(self, state):
        self.__init__(state["header"], state["calls"])

    def __repr__(self):
        h = self._header
        return f"<rowfast.Predictor {h['kind']}, {len(h['columns'])} input columns>"


def load(path):
    """Load a predictor written by :meth:`Predictor.save`."""
    try:
        with np.load(path, allow_pickle=False) as z:
            doc = json.loads(z["program"].tobytes())
            arrays = {k: z[k] for k in z.files if k != "program"}
    except (KeyError, zipfile.BadZipFile, UnicodeDecodeError) as e:
        raise ValueError(f"not a rowfast file: {e}") from e
    if not isinstance(doc, dict) or doc.get("format") != _FORMAT:
        raise ValueError("this file was written by an incompatible version of rowfast")

    def unpack(v):
        if isinstance(v, dict):
            return arrays[v["array"]] if "array" in v else float(v["float"])
        if isinstance(v, list):
            return [unpack(x) for x in v]
        return v

    calls = [(n, unpack(a)) for n, a in doc["calls"]]
    return Predictor(doc["header"], calls)
