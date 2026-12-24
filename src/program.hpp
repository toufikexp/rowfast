// A compiled pipeline: a flat list of operations over per-row registers.
//
// Every operation repeats the arithmetic of the scikit-learn step it stands
// for, in the same order, so results agree bit for bit with scikit-learn
// given the same single row. Three operations go through NumPy's own inner
// loops (matrix product, exp, log), because NumPy picks CPU-specific code for
// them whose last bit differs from a plain C loop.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "analyze.hpp"
#include "forest.hpp"
#include "tables.hpp"

namespace rowfast {

// Doubles that start on a cache line. Apple's BLAS library gives other last bits
// for other placements in memory, so the placement has to be the same always.
constexpr size_t kAlign = 64;
constexpr int32_t kAlignDoubles = kAlign / sizeof(double);

template <class T>
struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U>
    Aligned(const Aligned<U> &) {}
    T *allocate(size_t n) {
        return static_cast<T *>(::operator new(n * sizeof(T), std::align_val_t(kAlign)));
    }
    void deallocate(T *p, size_t) { ::operator delete(p, std::align_val_t(kAlign)); }
    template <class U>
    bool operator==(const Aligned<U> &) const { return true; }
    template <class U>
    bool operator!=(const Aligned<U> &) const { return false; }
};
using AlignedDoubles = std::vector<double, Aligned<double>>;

// Inner loops of NumPy ufuncs, callable without the GIL.
struct NumpyLoop {
    void (*fn)(char **, const std::intptr_t *, const std::intptr_t *, void *) = nullptr;
    void *data = nullptr;
};
struct NumpyLoops {
    NumpyLoop exp, log, add, matmul;
    NumpyLoop expit;  // SciPy's, only set when a program asks for it
};
inline NumpyLoops &numpy_loops() {
    static NumpyLoops loops;
    return loops;
}

inline void np_unary(const NumpyLoop &f, double *x, size_t n) {
    char *args[2] = {reinterpret_cast<char *>(x), reinterpret_cast<char *>(x)};
    const std::intptr_t dims[1] = {static_cast<std::intptr_t>(n)};
    const std::intptr_t steps[2] = {8, 8};
    if (n) f.fn(args, dims, steps, f.data);
}

// np.sum of a contiguous array (pairwise summation).
inline double np_sum(double *x, size_t n) {
    double acc = 0.0;
    char *a = reinterpret_cast<char *>(&acc);
    char *args[3] = {a, reinterpret_cast<char *>(x), a};
    const std::intptr_t dims[1] = {static_cast<std::intptr_t>(n)};
    const std::intptr_t steps[3] = {0, 8, 0};
    const NumpyLoop &f = numpy_loops().add;
    f.fn(args, dims, steps, f.data);
    return acc;
}

// sum + a * b, rounded once when fused and twice otherwise. Compilers fuse
// such expressions on ARM but not on x86, so the compiled code of SciPy and
// scikit-learn does one or the other; which one is found out when a pipeline
// is compiled.
template <bool Fused>
inline double madd(double a, double b, double sum) {
    return Fused ? std::fma(a, b, sum) : sum + a * b;
}

template <bool Fused>
inline double dot(const double *a, const double *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s = madd<Fused>(a[i], b[i], s);
    return s;
}

inline double expit(double v) { return 1.0 / (1.0 + std::exp(-v)); }

struct SparseRow {
    std::vector<int32_t> idx;
    std::vector<double> val;
    void clear() {
        idx.clear();
        val.clear();
    }
    void push(int32_t i, double v) {
        idx.push_back(i);
        val.push_back(v);
    }
};

enum class OpKind : uint8_t {
    gather, impute, indicator, center_scale, scale_shift, select,
    encode, onehot, onehot_sparse, ordinal,
    count, tfidf, scale_sparse, select_sparse, stack, stack_sparse,
    linear, linear_sparse, forest, forest_sparse,
};

enum class Post : uint8_t {
    none, expit, expit_twice, softmax, ovr, huber, exp,
};
enum class Label : uint8_t { value, argmax, positive, nonnegative };

struct Part {  // one input of a stack
    bool sparse;
    int32_t reg, offset, n;
};

struct Op {
    OpKind kind;
    int32_t in = 0, out = 0, n = 0;
    bool flag = false, flag2 = false;
    bool check_nan = false;  // reject NaN as well as infinity
    bool fused = false;      // sums of products round once per term (see madd)
    int32_t mode = 0;
    double lo = 0, hi = 0;
    AlignedDoubles a;
    std::vector<double> b;
    std::vector<int32_t> ia;
    std::vector<Part> parts;
    std::vector<CategoryTable> tables;
    // text
    AnalyzerSpec spec;
    std::unique_ptr<StringTable> vocab, stop;
    // linear: coefficients as stored by the estimator
    bool c_order = false;
    // trees
    Forest forest;
};

// Values of one row, already converted from Python objects.
struct RowView {
    const double *num;
    const int32_t *cat;
    const std::string_view *text;
    const uint8_t *lower;  // per text slot: ASCII, still to be lowercased
};

struct Scratch {
    AlignedDoubles d;            // dense registers, each on a cache line
    std::vector<SparseRow> s;    // sparse registers
    std::vector<double> wide;    // all-zero buffer to scatter a sparse row into
    std::vector<double> tmp;
    AlignedDoubles raw, proba;
    std::vector<int32_t> cat;    // input codes, then codes made by `encode`
    std::vector<std::string> low;
    std::vector<std::string_view> text;
    std::vector<uint8_t> lowered;
    AnalyzerBuffers analyzer;
    // single-row input buffers
    std::vector<double> in_num;
    std::vector<int32_t> in_cat;
    std::vector<std::string_view> in_text;
    std::vector<uint8_t> in_lower;
};

inline const WordTable *&word_chars() {
    static const WordTable *t = nullptr;
    return t;
}
inline const WordTable *&space_chars() {
    static const WordTable *t = nullptr;
    return t;
}

class Program {
public:
    std::vector<Op> ops;
    int32_t n_num = 0, n_cat = 0, n_text = 0;
    int32_t n_codes = 0;  // n_cat plus the codes produced by `encode`
    int32_t dense_size = 0, n_sparse = 0, wide_size = 0;
    int32_t n_raw = 0;  // 0: the pipeline ends with a transformer
    int32_t n_proba = 0;
    Post post = Post::none;
    Label label = Label::value;
    bool regressor = false;
    bool scipy_expit = false;  // use SciPy's own expit, not the system's exp
    // Where the last register lives, for pipelines without a model.
    bool out_sparse = false;
    int32_t out_reg = 0, out_n = 0;

    enum Want { want_raw, want_proba, want_label, want_features };

    // Runs one row. Afterwards sc.raw holds the raw scores and, for
    // want_proba, sc.proba the probabilities.
    void run(const RowView &row, Scratch &sc, Want want) const {
        std::copy(row.cat, row.cat + n_cat, sc.cat.begin());
        std::fill(sc.lowered.begin(), sc.lowered.end(), uint8_t(0));
        for (const Op &op : ops) step(op, row, sc);
        if (want == want_features) return;
        if (post == Post::exp) np_unary(numpy_loops().exp, sc.raw.data(), 1);
        if (want == want_proba) to_proba(sc);
    }

    int32_t label_index(const Scratch &sc) const {
        const AlignedDoubles &r = sc.raw;
        switch (label) {
            case Label::positive: return r[0] > 0;
            case Label::nonnegative: return r[0] >= 0;
            default: break;
        }
        int32_t best = 0;
        for (int32_t k = 1; k < n_raw; ++k)
            if (r[k] > r[best]) best = k;
        return best;
    }

    std::unique_ptr<Scratch> acquire() const {
        {
            std::lock_guard<std::mutex> g(pool_mutex_);
            if (!pool_.empty()) {
                std::unique_ptr<Scratch> s = std::move(pool_.back());
                pool_.pop_back();
                return s;
            }
        }
        std::unique_ptr<Scratch> s(new Scratch);
        s->d.resize(dense_size + 1);
        s->s.resize(n_sparse);
        s->wide.assign(wide_size, 0.0);
        s->raw.resize(n_raw + 1);
        s->proba.resize(std::max(n_proba, n_raw) + 1);
        s->cat.resize(n_codes + 1);
        s->low.resize(n_text);
        s->text.resize(n_text);
        s->lowered.resize(n_text);
        s->in_num.resize(n_num + 1);
        s->in_cat.resize(n_cat + 1);
        s->in_text.resize(n_text);
        s->in_lower.resize(n_text);
        return s;
    }
    void release(std::unique_ptr<Scratch> s) const {
        std::lock_guard<std::mutex> g(pool_mutex_);
        pool_.push_back(std::move(s));
    }

private:
    [[noreturn]] static void not_finite(bool nan) {
        throw std::invalid_argument(nan ? "Input X contains NaN."
                                        : "Input X contains infinity or a value too large.");
    }
    static void check(const double *x, size_t n, bool nan_too) {
        for (size_t i = 0; i < n; ++i) {
            if (std::isinf(x[i])) not_finite(false);
            if (nan_too && std::isnan(x[i])) not_finite(true);
        }
    }
    static double clip(double v, double lo, double hi) {
        return v < lo ? lo : (v > hi ? hi : v);  // NaN passes through
    }

    std::string_view doc(const RowView &row, Scratch &sc, int32_t t) const {
        if (!row.lower[t]) return row.text[t];
        if (!sc.lowered[t]) {
            const std::string_view s = row.text[t];
            std::string &low = sc.low[t];
            low.resize(s.size());
            for (size_t i = 0; i < s.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(s[i]);
                low[i] = static_cast<char>(c + ((unsigned(c) - 'A' < 26u) << 5));
            }
            sc.lowered[t] = 1;
        }
        return sc.low[t];
    }

    void step(const Op &op, const RowView &row, Scratch &sc) const {
        double *D = sc.d.data();
        const double *in = D + op.in;
        double *out = D + op.out;
        const int32_t n = op.n;
        switch (op.kind) {
            case OpKind::gather:
                for (int32_t i = 0; i < n; ++i) out[i] = row.num[op.ia[i]];
                break;
            case OpKind::impute: {
                check(in, n, op.check_nan);
                const double m = op.lo;
                if (std::isnan(m))
                    for (int32_t i = 0; i < n; ++i) out[i] = std::isnan(in[i]) ? op.a[i] : in[i];
                else
                    for (int32_t i = 0; i < n; ++i) out[i] = in[i] == m ? op.a[i] : in[i];
                break;
            }
            case OpKind::indicator: {
                const double m = op.lo;
                for (int32_t i = 0; i < n; ++i) {
                    const double v = in[op.ia[i]];
                    out[i] = (std::isnan(m) ? std::isnan(v) : v == m) ? 1.0 : 0.0;
                }
                break;
            }
            case OpKind::center_scale:
                check(in, n, false);
                std::copy(in, in + n, out);
                if (op.flag)
                    for (int32_t i = 0; i < n; ++i) out[i] -= op.a[i];
                if (op.flag2)
                    for (int32_t i = 0; i < n; ++i) out[i] /= op.b[i];
                if (op.mode)
                    for (int32_t i = 0; i < n; ++i) out[i] = clip(out[i], op.lo, op.hi);
                break;
            case OpKind::scale_shift:
                check(in, n, false);
                for (int32_t i = 0; i < n; ++i) {
                    double v = in[i] * op.a[i];
                    v += op.b[i];
                    out[i] = op.flag ? clip(v, op.lo, op.hi) : v;
                }
                break;
            case OpKind::select:
                for (int32_t i = 0; i < n; ++i) out[i] = in[op.ia[i]];
                break;
            case OpKind::encode:
                for (int32_t i = 0; i < n; ++i) {
                    const int32_t code = op.tables[i].of(in[i]);
                    if (code == kUnknownError)
                        throw std::invalid_argument("Found unknown category " +
                                                    std::to_string(in[i]) + " in column " +
                                                    std::to_string(i) + " during transform");
                    sc.cat[op.mode + i] = code;
                }
                break;
            case OpKind::onehot:
                std::fill(out, out + n, 0.0);
                for (int32_t c : op.ia)
                    if (sc.cat[c] >= 0) out[sc.cat[c]] = 1.0;
                break;
            case OpKind::onehot_sparse: {
                SparseRow &o = sc.s[op.out];
                o.clear();
                for (int32_t c : op.ia)
                    if (sc.cat[c] >= 0) o.push(sc.cat[c], 1.0);
                break;
            }
            case OpKind::ordinal:
                for (int32_t i = 0; i < n; ++i) out[i] = op.a[sc.cat[op.ia[i]]];
                break;
            case OpKind::count:
                count(op, doc(row, sc, op.in), sc);
                break;
            case OpKind::tfidf:
                tfidf(op, sc);
                break;
            case OpKind::scale_sparse: {
                const SparseRow &x = sc.s[op.in];
                SparseRow &o = sc.s[op.out];
                o.clear();
                for (size_t j = 0; j < x.idx.size(); ++j) {
                    if (!std::isfinite(x.val[j])) check(&x.val[j], 1, false);
                    double v = x.val[j] * op.a[x.idx[j]];
                    if (op.flag) v = clip(v, op.lo, op.hi);
                    o.push(x.idx[j], v);
                }
                break;
            }
            case OpKind::select_sparse: {
                const SparseRow &x = sc.s[op.in];
                SparseRow &o = sc.s[op.out];
                o.clear();
                for (size_t j = 0; j < x.idx.size(); ++j)
                    if (op.ia[x.idx[j]] >= 0) o.push(op.ia[x.idx[j]], x.val[j]);
                break;
            }
            case OpKind::stack:
                for (const Part &p : op.parts) {
                    double *o = out + p.offset;
                    if (!p.sparse) {
                        std::copy(D + p.reg, D + p.reg + p.n, o);
                        continue;
                    }
                    std::fill(o, o + p.n, 0.0);
                    const SparseRow &x = sc.s[p.reg];
                    for (size_t j = 0; j < x.idx.size(); ++j) o[x.idx[j]] = x.val[j];
                }
                break;
            case OpKind::stack_sparse: {
                SparseRow &o = sc.s[op.out];
                o.clear();
                for (const Part &p : op.parts) {
                    if (p.sparse) {
                        const SparseRow &x = sc.s[p.reg];
                        for (size_t j = 0; j < x.idx.size(); ++j)
                            o.push(x.idx[j] + p.offset, x.val[j]);
                    } else {
                        for (int32_t i = 0; i < p.n; ++i)
                            if (D[p.reg + i] != 0.0) o.push(p.offset + i, D[p.reg + i]);
                    }
                }
                break;
            }
            case OpKind::linear:
                linear(op, in, sc);
                break;
            case OpKind::linear_sparse:
                linear_sparse(op, sc);
                break;
            case OpKind::forest:
                run_forest(op, in, sc);
                break;
            case OpKind::forest_sparse: {
                const SparseRow &x = sc.s[op.in];
                // Validated first, so that the shared buffer is always left clean.
                for (double v : x.val)
                    if (!std::isfinite(op.flag ? double(float(v)) : v)) {
                        const double f = float(v);
                        check(&f, 1, true);
                    }
                double *w = sc.wide.data();
                for (size_t j = 0; j < x.idx.size(); ++j)
                    w[x.idx[j]] = op.flag ? double(float(x.val[j])) : x.val[j];
                accumulate(op, w, false, sc);
                for (int32_t i : x.idx) w[i] = 0.0;
                break;
            }
        }
    }

    static void count(const Op &op, std::string_view d, Scratch &sc) {
        SparseRow &o = sc.s[op.out];
        o.clear();
        Analyzer an(op.spec, sc.analyzer);
        std::vector<int32_t> &hits = o.idx;
        an.run(d, [&](std::string_view f) {
            const int32_t id = op.vocab->find(f);
            if (id >= 0) hits.push_back(op.ia[id]);
        });
        // Sorted feature indices with their counts, as after sort_indices().
        std::sort(hits.begin(), hits.end());
        size_t k = 0;
        for (size_t i = 0; i < hits.size();) {
            size_t j = i + 1;
            while (j < hits.size() && hits[j] == hits[i]) ++j;
            hits[k++] = hits[i];
            o.val.push_back(op.flag ? 1.0 : double(j - i));
            i = j;
        }
        hits.resize(k);
    }

    static void tfidf(const Op &op, Scratch &sc) {
        const SparseRow &x = sc.s[op.in];
        SparseRow &o = sc.s[op.out];
        if (&o != &x) o = x;
        double *v = o.val.data();
        const size_t n = o.val.size();
        if (op.flag) {  // sublinear_tf
            np_unary(numpy_loops().log, v, n);
            for (size_t j = 0; j < n; ++j) v[j] += 1.0;
        }
        if (op.flag2)
            for (size_t j = 0; j < n; ++j) v[j] *= op.a[o.idx[j]];
        if (op.mode == 0) return;
        double sum = 0.0;
        if (op.mode == 2) {
            sum = op.fused ? dot<true>(v, v, n) : dot<false>(v, v, n);
            if (sum != 0.0) sum = std::sqrt(sum);
        } else {
            for (size_t j = 0; j < n; ++j) sum += std::fabs(v[j]);
        }
        if (sum == 0.0) return;
        for (size_t j = 0; j < n; ++j) v[j] /= sum;
    }

    // x @ coef.T + intercept, through np.matmul's own loop.
    void linear(const Op &op, const double *x, Scratch &sc) const {
        const std::intptr_t n = op.n, k = n_raw;
        char *args[3] = {reinterpret_cast<char *>(const_cast<double *>(x)),
                         reinterpret_cast<char *>(const_cast<double *>(op.a.data())),
                         reinterpret_cast<char *>(sc.raw.data())};
        const std::intptr_t dims[4] = {1, 1, n, k};
        // op.a holds coef.T, either as rows of k values or as columns of n.
        const std::intptr_t s1 = op.c_order ? 8 * k : 8, s2 = op.c_order ? 8 : 8 * n;
        const std::intptr_t steps[9] = {0, 0, 0, 8 * n, 8, s1, s2, 8 * k, 8};
        const NumpyLoop &f = numpy_loops().matmul;
        f.fn(args, dims, steps, f.data);
        finish_linear(op, sc);
        // A NaN or infinity in x always reaches the scores.
        if (!std::isfinite(sc.raw[0])) check(x, n, true);
    }

    template <bool Fused>
    static void sparse_scores(const SparseRow &x, const double *c, double *r, int32_t k) {
        const size_t m = x.idx.size();
        if (k == 1) {
            double s = 0.0;
            for (size_t j = 0; j < m; ++j) s = madd<Fused>(x.val[j], c[x.idx[j]], s);
            r[0] = s;
            return;
        }
        std::fill(r, r + k, 0.0);
        for (size_t j = 0; j < m; ++j) {
            const double v = x.val[j];
            const double *cj = c + size_t(x.idx[j]) * k;
            for (int32_t q = 0; q < k; ++q) r[q] = madd<Fused>(v, cj[q], r[q]);
        }
    }

    void linear_sparse(const Op &op, Scratch &sc) const {
        const SparseRow &x = sc.s[op.in];
        double *r = sc.raw.data();
        if (op.fused)
            sparse_scores<true>(x, op.a.data(), r, n_raw);
        else
            sparse_scores<false>(x, op.a.data(), r, n_raw);
        finish_linear(op, sc);
        if (!std::isfinite(r[0])) check(x.val.data(), x.val.size(), true);
    }

    void finish_linear(const Op &op, Scratch &sc) const {
        for (int32_t k = 0; k < n_raw; ++k) sc.raw[k] += op.b[k];
    }

    void run_forest(const Op &op, const double *x, Scratch &sc) const {
        const int32_t n = op.n;
        if (op.flag) {  // the estimator works on float32 features
            sc.tmp.resize(n);
            for (int32_t i = 0; i < n; ++i) sc.tmp[i] = double(float(x[i]));
            x = sc.tmp.data();
        }
        bool nan = false, inf = false;
        for (int32_t i = 0; i < n; ++i) {
            nan |= x[i] != x[i];
            inf |= std::fabs(x[i]) > std::numeric_limits<double>::max();
        }
        if (inf && op.flag) not_finite(false);  // histogram boosting accepts infinity
        if (nan && op.check_nan) not_finite(true);
        accumulate(op, x, nan, sc);
    }

    void accumulate(const Op &op, const double *x, bool nan, Scratch &sc) const {
        double *r = sc.raw.data();
        std::copy(op.b.begin(), op.b.end(), r);
        if (nan)
            op.forest.add<true>(x, r, n_raw);
        else
            op.forest.add<false>(x, r, n_raw);
        if (op.mode > 0)
            for (int32_t k = 0; k < n_raw; ++k) r[k] /= double(op.mode);
    }

    void to_proba(Scratch &sc) const {
        const int32_t k = n_raw;
        const double *r = sc.raw.data();
        double *p = sc.proba.data();
        auto expit = [this](double v) {
            if (!scipy_expit) return rowfast::expit(v);
            np_unary(numpy_loops().expit, &v, 1);
            return v;
        };
        switch (post) {
            case Post::expit:
            case Post::expit_twice:
                p[1] = expit(post == Post::expit ? r[0] : 2 * r[0]);
                p[0] = 1 - p[1];
                break;
            case Post::softmax: {
                double top = r[0];
                for (int32_t i = 1; i < k; ++i) top = std::max(top, r[i]);
                for (int32_t i = 0; i < k; ++i) p[i] = r[i] - top;
                np_unary(numpy_loops().exp, p, k);
                const double s = np_sum(p, k);
                for (int32_t i = 0; i < k; ++i) p[i] /= s;
                break;
            }
            case Post::ovr:
                for (int32_t i = 0; i < k; ++i) p[i] = expit(r[i]);
                normalize(p, k);
                break;
            case Post::huber:
                if (k == 1) {
                    p[1] = (clip(r[0], -1, 1) + 1.0) / 2.0;
                    p[0] = 1.0 - p[1];
                } else {
                    for (int32_t i = 0; i < k; ++i) p[i] = (clip(r[i], -1, 1) + 1.0) / 2.0;
                    normalize(p, k);
                }
                break;
            default:
                std::copy(r, r + k, p);
        }
    }

    static void normalize(double *p, int32_t k) {
        double s = np_sum(p, k);
        if (s == 0) {
            std::fill(p, p + k, 1.0);
            s = k;
        }
        for (int32_t i = 0; i < k; ++i) p[i] /= s;
    }

    mutable std::mutex pool_mutex_;
    mutable std::vector<std::unique_ptr<Scratch>> pool_;
};

}  // namespace rowfast
