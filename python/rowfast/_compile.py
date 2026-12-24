"""Translate fitted scikit-learn objects into the calls that build a program.

Each supported class has one function below. A function receives the fitted
object and the symbolic block that enters it, emits operations, and returns
the block that leaves. Anything without an exact equivalent raises
UnsupportedStepError: a pipeline is either reproduced or refused.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import sklearn
from sklearn import ensemble, linear_model, svm, tree
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfTransformer,
    TfidfVectorizer,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from . import _rounding
from ._predictor import Predictor, UnsupportedStepError

_NONE, _UNKNOWN = -1, -2  # kNoOutput, kUnknownError
_POST = {n: i for i, n in enumerate("none expit expit_twice softmax ovr huber exp".split())}
_LABEL = {n: i for i, n in enumerate("value argmax positive nonnegative".split())}


def f64(a):
    return np.ascontiguousarray(a, dtype=np.float64).reshape(-1)


def i32(a):
    return np.ascontiguousarray(a, dtype=np.int32).reshape(-1)


def is_nan(v):
    return isinstance(v, (float, np.floating)) and v != v


def refuse(est, why):
    name = est if isinstance(est, str) else type(est).__name__
    raise UnsupportedStepError(f"{name}: {why}")


# Symbolic blocks -------------------------------------------------------------


@dataclass
class Raw:
    """Input columns not read yet; the next step decides how to read them."""

    cols: list
    scalar: bool = False  # a 1-D column, as text vectorizers want
    # (marker, fills) of an imputer on object columns, applied when encoding
    impute: tuple | None = None

    @property
    def n(self):
        return len(self.cols)


@dataclass
class Dense:
    reg: int
    n: int


@dataclass
class Sparse:
    reg: int
    n: int


class Builder:
    def __init__(self):
        self.calls = []
        self.slots = {"num_slot": [], "cat_slot": [], "text_slot": []}
        self.dense = self.sparse = self.derived = 0
        self.ops = []

    # Slots are declared before operations, so code slots made by `encode`
    # are numbered after all category slots once their number is known.
    def slot(self, kind, key, args):
        known = self.slots[kind]
        for i, (k, _) in enumerate(known):
            if key is not None and k == key:
                return i
        known.append((key, args))
        return len(known) - 1

    def op(self, name, *args):
        self.ops.append((name, list(args)))

    def new_dense(self, n):
        reg = self.dense
        self.dense += -(-n // 8) * 8  # as in _core: every register on a cache line
        return Dense(reg, n)

    def new_sparse(self, n):
        self.sparse += 1
        return Sparse(self.sparse - 1, n)

    def numbers(self, b, est):
        """The block as a dense or sparse numeric block."""
        if not isinstance(b, Raw):
            return b
        if b.impute is not None:
            refuse(est, "imputed object columns can only be followed by an encoder")
        if b.scalar:
            refuse(est, "a 1-D column can only be used by a text vectorizer")
        slots = [self.slot("num_slot", c, [c]) for c in b.cols]
        self.op("gather", i32(slots))
        return self.new_dense(b.n)

    def dense_only(self, b, est):
        b = self.numbers(b, est)
        if isinstance(b, Sparse):
            refuse(est, "sparse input is not supported")
        return b

    def finish(self):
        calls = [(k, a) for k, v in self.slots.items() for _, a in v]
        n_cat = len(self.slots["cat_slot"])
        for name, args in self.ops:
            if name in ("onehot", "ordinal"):
                args[0] = i32([s if s >= 0 else n_cat + ~s for s in args[0]])
            calls.append((name, args))
        return calls


# Transformers ------------------------------------------------------------------


def simple_imputer(est, b, B):
    marker = est.missing_values
    if est.strategy not in ("mean", "median", "most_frequent", "constant"):
        refuse(est, "a callable strategy is not supported")
    stats = est.statistics_
    if est._fit_dtype.kind not in "fiubO":
        refuse(est, f"dtype {est._fit_dtype} is not supported")
    if est._fit_dtype.kind == "O":
        if not isinstance(b, Raw) or b.impute is not None:
            refuse(est, "object columns must come straight from the input")
        if est.add_indicator:
            refuse(est, "add_indicator is not supported on object columns")
        if any(is_nan(s) for s in stats) and not est.keep_empty_features:
            refuse(est, "columns without any value in training are not supported")
        if not (is_nan(marker) or marker is None or isinstance(marker, str)):
            refuse(est, f"missing_values={marker!r} is not supported on object columns")
        fills = [s.item() if isinstance(s, np.generic) else s for s in stats]
        return Raw(b.cols, b.scalar, (marker, fills))
    if marker is None or not (is_nan(marker) or np.isreal(marker)):
        refuse(est, f"missing_values={marker!r} is not supported on numeric columns")
    marker = float(marker)
    x = B.dense_only(b, est)
    stats = np.asarray(stats, dtype=np.float64)
    features = est.indicator_.features_ if est.add_indicator else None
    if est.add_indicator:
        if est.indicator_.features != "missing-only" or est.indicator_.error_on_new:
            refuse(est, "this indicator setting is not supported")
    kept = np.arange(x.n)
    if not est.keep_empty_features and np.isnan(stats).any():
        kept = np.flatnonzero(~np.isnan(stats))
    # Dropped columns keep a NaN fill and are removed right after.
    B.op("impute", x.reg, f64(stats), marker, not np.isnan(marker))
    out = B.new_dense(x.n)
    if len(kept) < x.n:
        out = select_dense(out, kept, B)
    if features is not None and len(features):
        B.op("indicator", x.reg, x.n, i32(features), marker)
        out = stack([out, B.new_dense(len(features))], False, B)
    return out


def select_dense(b, columns, B):
    B.op("select", b.reg, b.n, i32(columns))
    return B.new_dense(len(columns))


def center_scale(b, B, center, scale, clip=False):
    empty = np.empty(0)
    B.op(
        "center_scale",
        b.reg,
        b.n,
        empty if center is None else f64(center),
        empty if scale is None else f64(scale),
        clip,
        -1.0,
        1.0,
    )
    return B.new_dense(b.n)


def scale_sparse(b, B, scale, clip=False):
    B.op("scale_sparse", b.reg, f64(scale), clip, -1.0, 1.0)
    return B.new_sparse(b.n)


def standard_scaler(est, b, B):
    b = B.numbers(b, est)
    scale = est.scale_ if est.with_std else None
    if isinstance(b, Sparse):
        return b if est.scale_ is None else scale_sparse(b, B, 1 / est.scale_)
    return center_scale(b, B, est.mean_ if est.with_mean else None, scale)


def robust_scaler(est, b, B):
    b = B.numbers(b, est)
    scale = est.scale_ if est.with_scaling else None
    if isinstance(b, Sparse):
        return b if scale is None else scale_sparse(b, B, 1.0 / scale)
    return center_scale(b, B, est.center_ if est.with_centering else None, scale)


def max_abs_scaler(est, b, B):
    b = B.numbers(b, est)
    if isinstance(b, Sparse):
        return scale_sparse(b, B, 1.0 / est.scale_, est.clip)
    return center_scale(b, B, None, est.scale_, est.clip)


def min_max_scaler(est, b, B):
    b = B.dense_only(b, est)
    lo, hi = map(float, est.feature_range)
    B.op("scale_shift", b.reg, f64(est.scale_), f64(est.min_), bool(est.clip), lo, hi)
    return B.new_dense(b.n)


def category_table(cats, codes, unknown, impute, i):
    """Arguments of a category table: keys, codes and the special codes."""
    keys, out = [], []
    none = nan = unknown
    has_none = has_nan = False
    for c, code in zip(cats.tolist(), codes):
        if c is None:
            none, has_none = code, True
        elif is_nan(c):
            nan, has_nan = code, True
        elif isinstance(c, (str, bool, int, float)):
            if isinstance(c, int) and not -(2**63) <= int(c) < 2**63:
                refuse("Encoder", "integer categories beyond 64 bits are not supported")
            keys.append(int(c) if isinstance(c, bool) else c)
            out.append(code)
        else:
            refuse("Encoder", f"categories of type {type(c).__name__} are not supported")
    if impute is not None:
        marker, fills = impute
        fill = fills[i]

        def code_of(v):
            if v is None:
                return none
            if is_nan(v):
                return nan
            return out[keys.index(v)] if v in keys else unknown

        code = code_of(fill)
        if marker is None:
            none, has_none = code, True
        elif is_nan(marker):
            nan, has_nan = code, True
        else:
            if marker in keys:
                k = keys.index(marker)
                del keys[k], out[k]
            keys.append(marker)
            out.append(code)
        if not is_nan(marker):
            nan = _UNKNOWN  # NaN is an error for an imputer with another marker
    # In a row on its own None simply means missing, so it is read as NaN
    # when that is the only kind of missing value the encoder knows.
    row_none = nan if has_nan and not has_none else none
    return keys, i32(out), i32([none, row_none, nan, unknown])


def code_slots(est, b, B, codes, unknown, limit):
    """Slots holding the encoded columns of b."""
    if isinstance(b, Raw):
        if b.scalar:
            refuse(est, "a 1-D column is not supported")
        slots = []
        for i, c in enumerate(b.cols):
            t = category_table(est.categories_[i], codes[i], unknown[i], b.impute, i)
            slots.append(B.slot("cat_slot", None, [c, *t, limit]))
        return slots
    if isinstance(b, Sparse):
        refuse(est, "sparse input is not supported")
    tables = [
        category_table(est.categories_[i], codes[i], unknown[i], None, i) for i in range(b.n)
    ]
    for cats in est.categories_:
        if cats.dtype.kind not in "fiub":
            refuse(est, "numeric values met categories of another type")
    B.op("encode", b.reg, [list(t) for t in tables], limit)
    first = B.derived
    B.derived += b.n
    return [~(first + i) for i in range(b.n)]


def grouped(est, i):
    """Index of each category once infrequent ones are grouped, and the index
    of that group or None."""
    codes = np.arange(len(est.categories_[i]))
    if not est._infrequent_enabled or est._infrequent_indices[i] is None:
        return codes, None
    mapping = np.asarray(est._default_to_infrequent_mappings[i])
    codes[: len(mapping)] = mapping  # OrdinalEncoder leaves out the missing category
    return codes, int(mapping[est._infrequent_indices[i][0]])


def one_hot_encoder(est, b, B):
    codes, unknown, start = [], [], 0
    drop = est._drop_idx_after_grouping
    for i in range(len(est.categories_)):
        c, rare = grouped(est, i)
        u = _UNKNOWN if est.handle_unknown == "error" else _NONE
        if est.handle_unknown in ("infrequent_if_exist", "warn") and rare is not None:
            u = rare
        if drop is not None and drop[i] is not None:
            d = int(drop[i])
            if u >= 0:
                u = _NONE if u == d else u - (u > d)
            c = np.where(c == d, _NONE, c - (c > d))
        codes.append([int(v) + start if v >= 0 else _NONE for v in c])
        unknown.append(u + start if u >= 0 else u)
        start += est._n_features_outs[i]
    slots = code_slots(est, b, B, codes, unknown, start)
    B.op("onehot", slots, start, bool(est.sparse_output))
    return B.new_sparse(start) if est.sparse_output else B.new_dense(start)


def ordinal_encoder(est, b, B):
    if np.dtype(est.dtype).kind not in "fiu" or np.dtype(est.dtype) == np.float32:
        refuse(est, f"dtype={est.dtype} is not supported")
    codes, unknown, values = [], [], []
    for i in range(len(est.categories_)):
        c, rare = grouped(est, i)
        v = c.astype(np.float64)
        if i in est._missing_indices:
            v[est._missing_indices[i]] = est.encoded_missing_value
        codes.append(list(range(len(values), len(values) + len(v))))
        values.extend(v)
        unknown.append(_UNKNOWN)
        if est.handle_unknown == "use_encoded_value":
            unknown[-1] = len(values)
            values.append(est.unknown_value)
    slots = code_slots(est, b, B, codes, unknown, len(values))
    B.op("ordinal", slots, f64(values))
    return B.new_dense(len(slots))


_TOKEN_PATTERNS = {r"(?u)\b\w\w+\b": 2, r"\b\w\w+\b": 2, r"(?u)\b\w+\b": 1, r"\b\w+\b": 1}
_ANALYZERS = {"word": 0, "char": 1, "char_wb": 2}


def count_vectorizer(est, b, B):
    if not (isinstance(b, Raw) and b.scalar and b.impute is None):
        refuse(est, "text must come straight from one input column, selected as a string")
    if est.input != "content":
        refuse(est, f"input={est.input!r} is not supported")
    if est.preprocessor is not None or callable(est.strip_accents):
        refuse(est, "a custom preprocessor is not supported")
    if est.analyzer not in _ANALYZERS:
        refuse(est, "a custom analyzer is not supported")
    min_cps, stop = 2, None
    if est.analyzer == "word":
        if est.tokenizer is not None:
            refuse(est, "a custom tokenizer is not supported")
        if est.token_pattern not in _TOKEN_PATTERNS:
            refuse(est, f"token_pattern={est.token_pattern!r} is not supported")
        min_cps = _TOKEN_PATTERNS[est.token_pattern]
        stop = est.get_stop_words()
        stop = None if stop is None else sorted(stop)
    if np.dtype(est.dtype) not in (np.float64, np.int64):
        refuse(est, f"dtype={est.dtype} is not supported")
    lo, hi = map(int, est.ngram_range)
    if lo < 1:
        refuse(est, f"ngram_range={est.ngram_range} is not supported")
    vocab = est.vocabulary_
    n = len(vocab)
    c = b.cols[0]
    accents = est.strip_accents
    slot = B.slot("text_slot", (c, est.lowercase, accents), [c, bool(est.lowercase), accents])
    B.op(
        "count",
        slot,
        [str(t) for t in vocab],
        i32(list(vocab.values())),
        n,
        bool(est.binary),
        _ANALYZERS[est.analyzer],
        lo,
        hi,
        min_cps,
        stop,
    )
    return B.new_sparse(n)


def tfidf_transformer(est, b, B):
    b = B.numbers(b, est)
    if isinstance(b, Dense):
        refuse(est, "dense input is not supported")
    if est.norm not in ("l1", "l2", None):
        refuse(est, f"norm={est.norm!r} is not supported")
    idf = est.idf_ if est.use_idf else np.empty(0)
    if idf.dtype != np.float64:
        refuse(est, "only float64 weights are supported")
    norm = {None: 0, "l1": 1, "l2": 2}[est.norm]
    fused = est.norm == "l2" and _rounding.norm_is_fused()
    B.op("tfidf", b.reg, b.n, f64(idf), bool(est.sublinear_tf), norm, fused)
    return B.new_sparse(b.n)


def tfidf_vectorizer(est, b, B):
    if np.dtype(est.dtype) != np.float64:
        refuse(est, f"dtype={est.dtype} is not supported")
    return tfidf_transformer(est._tfidf, count_vectorizer(est, b, B), B)


def function_transformer(est, b, B):
    if est.func is not None or est.validate:
        refuse(est, "only the identity function is supported")
    return b


def selector(est, b, B):
    if type(est)._transform is not SelectorMixin._transform:
        refuse(est, "not supported")
    if type(est).transform is not SelectorMixin.transform:
        refuse(est, "not supported")
    keep = est.get_support()
    b = B.numbers(b, est)
    if isinstance(b, Dense):
        return select_dense(b, np.flatnonzero(keep), B)
    index = np.where(keep, np.cumsum(keep) - 1, -1)
    B.op("select_sparse", b.reg, i32(index), int(keep.sum()))
    return B.new_sparse(int(keep.sum()))


def stack(blocks, sparse, B):
    parts = []
    for b in blocks:
        parts += [isinstance(b, Sparse), b.reg, b.n]
    n = sum(b.n for b in blocks)
    B.op("stack", i32(parts), sparse)
    return B.new_sparse(n) if sparse else B.new_dense(n)


def feature_union(est, b, B):
    if est.transformer_weights:
        refuse(est, "transformer_weights is not supported")
    out = []
    for _, t in est.transformer_list:
        if isinstance(t, str) and t == "drop":
            continue
        out.append(B.numbers(transform(t, b, B), est))
    if not out:
        refuse(est, "no transformers")
    return stack(out, any(isinstance(o, Sparse) for o in out), B)


def subset(b, cols, scalar, est, B):
    if isinstance(b, Raw):
        if b.scalar or b.impute is not None:
            refuse(est, "this input is not supported")
        return Raw([b.cols[c] for c in cols], scalar)
    if scalar:
        refuse(est, "a 1-D column must come straight from the input")
    if isinstance(b, Sparse):
        refuse(est, "sparse input is not supported")
    return select_dense(b, cols, B)


def column_transformer(est, b, B):
    if est.transformer_weights:
        refuse(est, "transformer_weights is not supported")
    out = []
    for name, t, cols in est.transformers_:
        if isinstance(t, str) and t == "drop":
            continue
        index = [int(i) for i in est._transformer_to_input_indices[name]]
        if not index:
            continue
        scalar = isinstance(cols, (str, int, np.integer)) and not isinstance(cols, bool)
        out.append(B.numbers(transform(t, subset(b, index, scalar, est, B), B), est))
    if not out:
        refuse(est, "no transformers")
    return stack(out, bool(est.sparse_output_), B)


_TRANSFORMERS = {
    SimpleImputer: simple_imputer,
    StandardScaler: standard_scaler,
    RobustScaler: robust_scaler,
    MaxAbsScaler: max_abs_scaler,
    MinMaxScaler: min_max_scaler,
    OneHotEncoder: one_hot_encoder,
    OrdinalEncoder: ordinal_encoder,
    CountVectorizer: count_vectorizer,
    TfidfVectorizer: tfidf_vectorizer,
    TfidfTransformer: tfidf_transformer,
    FunctionTransformer: function_transformer,
    FeatureUnion: feature_union,
    ColumnTransformer: column_transformer,
}


def transform(est, b, B):
    if est is None or (isinstance(est, str) and est == "passthrough"):
        return b
    if type(est) is Pipeline:
        for _, step in est.steps:
            b = transform(step, b, B)
        return b
    # Exact types only: a subclass may override anything.
    handler = _TRANSFORMERS.get(type(est))
    if handler is None:
        if isinstance(est, SelectorMixin) and type(est).__module__.startswith("sklearn."):
            handler = selector
        else:
            refuse(est, "this step is not supported")
    check_is_fitted(est)
    return handler(est, b, B)


# Models ------------------------------------------------------------------------


@dataclass
class Output:
    post: str
    label: str
    proba: bool


def linear(est, b, B):
    coef = est.coef_
    if not isinstance(coef, np.ndarray):
        refuse(est, "sparse coefficients are not supported")
    if coef.dtype != np.float64:
        refuse(est, "a model fitted on float32 data is not supported")
    classifier = hasattr(est, "classes_")
    if classifier and coef.ndim == 1:  # binary RidgeClassifier
        coef = coef.reshape(1, -1)
    if coef.ndim != (2 if classifier else 1):
        refuse(est, "multi-output models are not supported")
    k = coef.shape[0] if classifier else 1
    n = coef.shape[-1]
    intercept = np.broadcast_to(np.asarray(est.intercept_, dtype=np.float64).reshape(-1), (k,))
    b = B.numbers(b, est)
    if b.n != n:
        refuse(est, f"expects {n} features, but the previous step gives {b.n}")
    coef_t = coef.T
    sparse = isinstance(b, Sparse)
    by_feature = sparse or coef_t.flags.c_contiguous
    flat = f64(coef_t) if by_feature else f64(coef)
    fused = sparse and _rounding.sparse_product_is_fused(k, est.coef_.ndim)
    B.op("linear", b.reg, n, sparse, flat, by_feature, f64(intercept), fused)
    return k


def logistic(est, b, B):
    k = linear(est, b, B)
    if len(est.classes_) <= 2:
        return Output("expit", "positive", True)
    if k != len(est.classes_):
        refuse(est, "unexpected coefficients")
    return Output("softmax", "argmax", True)


def sgd_classifier(est, b, B):
    k = linear(est, b, B)
    label = "positive" if k == 1 else "argmax"
    if est.loss == "log_loss":
        return Output("expit" if k == 1 else "ovr", label, True)
    if est.loss == "modified_huber":
        return Output("huber", label, True)
    return Output("none", label, False)


def linear_classifier(est, b, B):
    if type(est) is linear_model.RidgeClassifier and est._label_binarizer.y_type_.startswith(
        "multilabel"
    ):
        refuse(est, "multi-label targets are not supported")
    k = linear(est, b, B)
    return Output("none", "positive" if k == 1 else "argmax", False)


def linear_regressor(est, b, B):
    linear(est, b, B)
    return Output("none", "value", False)


def preorder(left, right):
    """Order of a tree's nodes with every left child right after its parent."""
    order, stack = [], [0]
    while stack:
        i = stack.pop()
        order.append(i)
        if left[i] >= 0:
            stack.append(right[i])
            stack.append(left[i])
    return np.asarray(order)


def add_forest(est, b, B, trees, width, init, float32, divide, check_nan, scale=0.0):
    """trees: tuples (left, right, feature, threshold, nan_left, values),
    with left < 0 at leaves."""
    out = [[] for _ in range(5)]
    roots, at, leaves = [], 0, 0
    for left, right, feature, threshold, nan_left, values in trees:
        order = preorder(left, right)
        place = np.empty(len(left), dtype=np.int64)
        place[order] = np.arange(len(order))
        left, right = left[order], right[order]
        leaf = left < 0
        ids = leaves + np.cumsum(leaf) - 1
        out[0].append(np.where(leaf, 0.0, threshold[order]))
        out[1].append(np.where(leaf, ~ids, feature[order]))
        out[2].append(np.where(leaf, 0, at + place[np.where(leaf, 0, right)]))
        out[3].append(np.where(leaf, 0, nan_left[order]))
        out[4].append(values[order][leaf])
        roots.append(at)
        at += len(order)
        leaves += int(leaf.sum())
    if at >= 2**31 - 1:
        refuse(est, "too many tree nodes")
    cat = [np.concatenate(o) for o in out]
    b = B.numbers(b, est)
    if b.n != est.n_features_in_:
        refuse(est, f"expects {est.n_features_in_} features, but the previous step gives {b.n}")
    B.op(
        "forest",
        b.reg,
        b.n,
        isinstance(b, Sparse),
        f64(cat[0]),
        i32(cat[1]),
        i32(cat[2]),
        i32(cat[3]),
        i32(roots),
        f64(cat[4]),
        width,
        f64(init),
        float32,
        divide,
        check_nan,
        float(scale),
    )


def cart(est, scale=None):
    t = est.tree_
    if getattr(est, "is_categorical_", None) is not None:
        refuse(est, "native categorical splits are not supported")
    nodes = t.__getstate__()["nodes"]
    values = t.value[:, 0, :]
    if scale is not None:
        values = scale * values
    return (
        nodes["left_child"],
        nodes["right_child"],
        nodes["feature"],
        nodes["threshold"],
        nodes["missing_go_to_left"],
        values,
    )


def averaged_trees(est, b, B):
    if est.n_outputs_ != 1:
        refuse(est, "multi-output models are not supported")
    if getattr(est, "is_categorical_", None) is not None:
        refuse(est, "native categorical splits are not supported")
    single = isinstance(est, tree.BaseDecisionTree)
    members = [est] if single else est.estimators_
    classifier = hasattr(est, "classes_")
    k = len(est.classes_) if classifier else 1
    add_forest(
        est, b, B, [cart(t) for t in members], k, np.zeros(k), True, 0 if single else len(members), False
    )
    return Output("none", "argmax" if classifier else "value", classifier)


_LOSS_POST = {
    "HalfBinomialLoss": "expit",
    "ExponentialLoss": "expit_twice",
    "HalfMultinomialLoss": "softmax",
}


def gradient_boosting(est, b, B):
    if est.init_ != "zero" and type(est.init_).__module__ != "sklearn.dummy":
        refuse(est, "a custom init estimator is not supported")
    if getattr(est, "is_categorical_", None) is not None:
        refuse(est, "native categorical splits are not supported")
    init = est._raw_predict_init(np.zeros((1, est.n_features_in_), dtype=np.float32))[0]
    rate = est.learning_rate
    fused = _rounding.boosting_is_fused()
    trees = [cart(t, None if fused else rate) for stage in est.estimators_ for t in stage]
    add_forest(est, b, B, trees, 1, init, True, 0, True, rate if fused else 0.0)
    if not hasattr(est, "classes_"):
        return Output("none", "value", False)
    post = _LOSS_POST[type(est._loss).__name__]
    return Output(post, "argmax" if post == "softmax" else "nonnegative", True)


def hist_gradient_boosting(est, b, B):
    if est._preprocessor is not None:
        refuse(est, "native categorical features are not supported")
    trees = []
    for stage in est._predictors:
        for p in stage:
            n = p.nodes
            leaf = n["is_leaf"].astype(bool)
            left = np.where(leaf, -1, n["left"].astype(np.int64))
            right = np.where(leaf, -1, n["right"].astype(np.int64))
            trees.append(
                (left, right, n["feature_idx"], n["num_threshold"], n["missing_go_to_left"], n["value"][:, None])
            )
    b = B.dense_only(b, est)
    init = np.asarray(est._baseline_prediction, dtype=np.float64).reshape(-1)
    add_forest(est, b, B, trees, 1, init, False, 0, False)
    if not hasattr(est, "classes_"):
        link = type(est._loss.link).__name__
        post = {"IdentityLink": "none", "LogLink": "exp"}.get(link)
        if post is None:
            refuse(est, f"loss={est.loss!r} is not supported")
        return Output(post, "value", False)
    post = _LOSS_POST[type(est._loss).__name__]
    return Output(post, "argmax" if post == "softmax" else "positive", True)


_MODELS = {
    linear_model.LogisticRegression: logistic,
    linear_model.LogisticRegressionCV: logistic,
    linear_model.SGDClassifier: sgd_classifier,
    linear_model.RidgeClassifier: linear_classifier,
    svm.LinearSVC: linear_classifier,
    linear_model.LinearRegression: linear_regressor,
    linear_model.Ridge: linear_regressor,
    linear_model.RidgeCV: linear_regressor,
    linear_model.Lasso: linear_regressor,
    linear_model.LassoCV: linear_regressor,
    linear_model.ElasticNet: linear_regressor,
    linear_model.ElasticNetCV: linear_regressor,
    linear_model.SGDRegressor: linear_regressor,
    linear_model.HuberRegressor: linear_regressor,
    svm.LinearSVR: linear_regressor,
    tree.DecisionTreeClassifier: averaged_trees,
    tree.DecisionTreeRegressor: averaged_trees,
    tree.ExtraTreeClassifier: averaged_trees,
    tree.ExtraTreeRegressor: averaged_trees,
    ensemble.RandomForestClassifier: averaged_trees,
    ensemble.RandomForestRegressor: averaged_trees,
    ensemble.ExtraTreesClassifier: averaged_trees,
    ensemble.ExtraTreesRegressor: averaged_trees,
    ensemble.GradientBoostingClassifier: gradient_boosting,
    ensemble.GradientBoostingRegressor: gradient_boosting,
    ensemble.HistGradientBoostingClassifier: hist_gradient_boosting,
    ensemble.HistGradientBoostingRegressor: hist_gradient_boosting,
}


# Whole pipelines -----------------------------------------------------------------


def first_step(est):
    """The step that reads the input, seen through nested pipelines."""
    while type(est) is Pipeline:
        steps = [s for _, s in est.steps if s is not None and s != "passthrough"]
        if not steps:
            return None
        est = steps[0]
    if type(est) is FeatureUnion:
        steps = [t for _, t in est.transformer_list if not isinstance(t, str)]
        return first_step(steps[0]) if steps else None
    return est


def compile_pipeline(est, check=None):
    if not sklearn.__version__.startswith("1.10."):
        raise UnsupportedStepError(
            f"compiling needs scikit-learn 1.10, found {sklearn.__version__}"
        )
    check_is_fitted(est)
    B = Builder()
    documents = isinstance(first_step(est), CountVectorizer)
    names = getattr(est, "feature_names_in_", None)
    if documents:
        columns, b = ["document"], Raw([0], scalar=True)
    else:
        columns = list(range(est.n_features_in_)) if names is None else [str(c) for c in names]
        b = Raw(list(range(len(columns))))

    steps = [est]
    while type(steps[-1]) is Pipeline:
        steps[-1:] = [s for _, s in steps[-1].steps if s is not None and s != "passthrough"]
    model = _MODELS.get(type(steps[-1]))
    if model is None and hasattr(steps[-1], "predict") and type(steps[-1]) not in _TRANSFORMERS:
        refuse(steps[-1], "this model is not supported")
    for s in steps[:-1] if model else steps:
        b = transform(s, b, B)

    header = {
        "columns": columns,
        "named": names is not None,
        "documents": documents,
        "kind": "features",
        "proba": False,
        "classes": None,
        "classes_dtype": None,
        "scipy_expit": False,
    }
    if model is None:
        b = B.numbers(b, est)
        B.op("finish_features", b.reg, b.n, isinstance(b, Sparse))
    else:
        last = steps[-1]
        check_is_fitted(last)
        out = model(last, b, B)
        classes = getattr(last, "classes_", None)
        header["kind"] = "regressor" if classes is None else "classifier"
        header["proba"] = out.proba
        if out.proba and out.post in ("expit", "expit_twice", "ovr"):
            header["scipy_expit"] = not _rounding.expit_is_system()
        if classes is not None:
            if len(classes) < 2:
                refuse(last, "a single class is not supported")
            header["classes"] = classes.tolist()
            header["classes_dtype"] = "object" if classes.dtype.kind == "O" else classes.dtype.str
            if not all(isinstance(c, (str, bool, int, float)) for c in header["classes"]):
                refuse(last, "class labels must be strings or numbers")
        B.op(
            "finish_model",
            _POST[out.post],
            _LABEL[out.label],
            len(classes) if out.proba else 0,
            classes is None,
        )
    p = Predictor(header, B.finish())
    if check is not None:
        verify(p, est, check)
    return p


def rows_of(X):
    """X split into one-row inputs of the same type."""
    if hasattr(X, "iloc"):
        return [X.iloc[i : i + 1] for i in range(len(X))]
    return [X[i : i + 1] for i in range(len(X))]


def verify(p, est, X):
    """Raise RuntimeError unless p equals est on every row of X, bit for bit."""
    methods = ["transform"]
    if p._header["kind"] != "features":
        methods = ["predict"]
        if p._header["kind"] == "classifier":
            methods.append("decision_function" if hasattr(est, "decision_function") else "predict")
        if p._header["proba"]:
            methods.append("predict_proba")
    if not hasattr(X, "iloc"):
        X = X if isinstance(X, np.ndarray) else list(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in dict.fromkeys(methods):
            got = getattr(p, name)(X)
            for i, r in enumerate(rows_of(X)):
                want = _rounding.result_of(est, name, r, got[i])
                if not _rounding.same(got[i], want):
                    raise RuntimeError(
                        f"{name} differs from scikit-learn, first at row {i}: "
                        f"{got[i]!r} instead of {want!r}"
                    )
