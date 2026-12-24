# rowfast

Compile a fitted scikit-learn pipeline, text and categories included, into a
native predictor that answers one row in microseconds with the same bits as
scikit-learn.

```python
import rowfast

pipe.fit(X, y)                            # any supported scikit-learn pipeline
fast = rowfast.compile(pipe, check=X[:100])  # verified against pipe, row by row

fast.predict_proba_one({"age": 41, "city": "Oran", "note": "late again"})
fast.predict_proba(X)                     # batches work too

fast.save("model.rowfast")                # arrays and JSON, no pickle
rowfast.load("model.rowfast")             # needs NumPy only, not scikit-learn
```

Install with `pip install "rowfast[compile]"` where pipelines are compiled, and
with `pip install rowfast` where saved predictors only run.

A pipeline is either reproduced exactly or refused: a step or option without an
exact equivalent raises `rowfast.UnsupportedStepError` when compiling.

## Speed

One prediction, starting from a Python dict, median in microseconds. Rows change
on every call. One core of a 2.1 GHz Xeon, Python 3.13, scikit-learn 1.10.

| Pipeline | scikit-learn | ONNX Runtime | ONNX, arrays ready | rowfast |
|---|---:|---:|---:|---:|
| table + text, logistic regression | 5424 | 125 | 108 | 5.3 |
| table + text, 100-tree random forest | 16824 | 99 | 86 | 7.3 |
| table, logistic regression | 6765 | 56 | 38 | 1.0 |
| table, 100-tree random forest | 16159 | 38 | 28 | 3.4 |
| table, histogram gradient boosting | 6372 | 61 | 42 | 7.1 |
| 8 numbers, logistic regression | 1388 | 35 | 13 | 0.8 |
| AG News articles, logistic regression | 843 | 163 | 160 | 3.8 |

"Arrays ready" leaves out the time ONNX Runtime users spend turning a row into
arrays. The tables are synthetic (8 numeric columns, 4 categorical ones, one
text); the articles are real. The machine is shared, and medians moved by up to
a factor of two between runs. Nearly all of scikit-learn's time per row is
checking and converting input, so the gain on large batches is much smaller:
about 2 to 9 times on one core here.

A one-row data frame costs more than a dict, because taking values out of a
data frame takes tens of microseconds. `python bench/bench_single_row.py`
repeats the measurements.

## Exactness

* Results equal scikit-learn's for **the same row predicted on its own**, bit for
  bit. The test suite checks this for every supported step and model and on
  randomly assembled pipelines.
* A scikit-learn batch can differ from its own single-row results in the last
  digits, for linear models on dense features (the BLAS library sums in another
  order) and for histogram boosting with 8 classes or more. rowfast gives the
  single-row result in both cases.
* Numbers are computed in float64. For `float32` columns scikit-learn's scalers
  work in float32, so results then agree only to float32 precision.
* In a dict or tuple, `None` means a missing value.
* The last bit can depend on how SciPy and scikit-learn were built, for example
  on ARM processors. rowfast measures this when it compiles a pipeline and rounds
  the same way, so results match the machine where the pipeline was compiled.
* On Intel Macs, Apple's math library rounds a dense product differently depending
  on where the numbers lie in memory, so scikit-learn's own last digit can change
  between two calls with the same row. rowfast keeps the numbers in a fixed place:
  it always gives the same answer, one that scikit-learn gives too.

For comparison, models converted with skl2onnx compute in float32. That moved
probabilities by about 1e-7 here, and by up to 0.18 on 5% of the rows for
histogram boosting. The default conversion of text vectorizers also splits words
on ASCII letters only, so French or Arabic text gives wrong probabilities unless
the `tokenexp` option is set.

## What is supported

* **Composition:** `Pipeline`, `ColumnTransformer`, `FeatureUnion`, `passthrough`
* **Numbers:** `SimpleImputer`, `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`,
  `RobustScaler`
* **Categories:** `OneHotEncoder` and `OrdinalEncoder`, with dropped, infrequent,
  unknown and missing categories
* **Text:** `CountVectorizer`, `TfidfVectorizer`, `TfidfTransformer`; word, char
  and char_wb n-grams, stop words, accent stripping, any script
* **Selection:** scikit-learn's own feature selectors
* **Linear models:** logistic regression, SGD, ridge, lasso, elastic net, Huber,
  `LinearSVC`, `LinearSVR`
* **Trees:** decision trees, random forests, extra trees, gradient boosting,
  histogram gradient boosting

Not supported yet: custom tokenizers and token patterns, `FunctionTransformer`
with a function, PCA and other decompositions, naive Bayes, kernel SVMs, nearest
neighbours, neural networks, native categorical splits, multi-output models,
XGBoost and LightGBM.

Compiling needs scikit-learn 1.10. rowfast is built and tested, with the whole
test suite, on the systems scikit-learn 1.10 has packages for: Linux (x86-64 and
ARM), macOS (Intel and Apple silicon) and Windows (x64 and ARM), with Python 3.12
to 3.15 and the free-threaded 3.14 and 3.15. Alpine Linux and 32-bit systems are
not covered.

## Other projects

* [sklearn-onnx](https://github.com/onnx/sklearn-onnx) with ONNX Runtime: far more
  steps and platforms; float32 arithmetic.
* [sklearn2pmml](https://github.com/jpmml/sklearn2pmml): very wide coverage and
  float64 arithmetic, for the Java virtual machine.
* [react-native-learnkit](https://github.com/benjaminharringtonrose/react-native-learnkit):
  a C++ engine with wide coverage, for mobile apps.
* [Timber](https://github.com/kossisoroyce/timber),
  [Treelite](https://github.com/dmlc/treelite): compile models, mainly trees, not
  text or categorical preprocessing.

## Development

```
pip install ".[test]"
pytest
ROWFAST_RANDOM=500 pytest tests/test_random_pipelines.py
```

BSD 3-Clause license.
