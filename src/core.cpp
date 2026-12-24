// Python bindings: building a program, converting Python rows, running it.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL rowfast_ARRAY_API
#define PY_UFUNC_UNIQUE_SYMBOL rowfast_UFUNC_API
#include <numpy/ndarraytypes.h>
#include <numpy/ufuncobject.h>

#include <atomic>
#include <system_error>
#include <thread>

#include "program.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace rowfast {

using Doubles = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Ints = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Matrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

static AlignedDoubles vec(const Doubles &a) { return {a.data(), a.data() + a.size()}; }
static std::vector<double> plain(const Doubles &a) { return {a.data(), a.data() + a.size()}; }
static std::vector<int32_t> vec(const Ints &a) { return {a.data(), a.data() + a.size()}; }

static void require(bool ok, const char *what) {
    if (!ok) throw nb::value_error((std::string("invalid program: ") + what).c_str());
}

// Text --------------------------------------------------------------------

// UTF-8 view of a str. Lone surrogates, which UTF-8 rejects, go through
// `surrogatepass`; the encoded copy is appended to keep.
static std::string_view utf8(PyObject *s, std::vector<nb::object> &keep) {
    Py_ssize_t n;
    if (const char *p = PyUnicode_AsUTF8AndSize(s, &n)) return {p, size_t(n)};
    if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) throw nb::python_error();
    PyErr_Clear();
    nb::object b = nb::steal(PyUnicode_AsEncodedString(s, "utf-8", "surrogatepass"));
    if (!b.is_valid()) throw nb::python_error();
    keep.push_back(b);
    return {PyBytes_AS_STRING(b.ptr()), size_t(PyBytes_GET_SIZE(b.ptr()))};
}

struct TextSlot {
    int32_t column;
    bool lowercase;
    nb::object strip;  // callable applied after lowercasing, or None
};

// Program with what is needed to read Python values -------------------------

struct CatSlot {
    int32_t column;
    CategoryTable table;
};

static int32_t unknown_value(PyObject *v, const std::string &column) {
    nb::object r = nb::steal(PyObject_Repr(v));
    if (!r.is_valid()) throw nb::python_error();
    throw nb::value_error(("Found unknown category " + nb::cast<std::string>(nb::str(r)) +
                           " in column " + column + " during transform")
                              .c_str());
}

class Core {
public:
    Program p;
    std::vector<int32_t> num_slots;  // input column of each numeric slot
    std::vector<CatSlot> cat_slots;
    std::vector<TextSlot> text_slots;
    std::vector<nb::object> names;  // column names or positions, for lookups
    std::vector<std::string> shown;  // the same, for messages
    bool documents = false;  // rows are plain strings
    bool ready = false;

    // Inputs ----------------------------------------------------------------

    void set_columns(nb::list columns, bool docs) {
        for (nb::handle h : columns) {
            nb::object o = nb::borrow(h);
            if (PyUnicode_CheckExact(o.ptr())) {
                PyObject *s = o.release().ptr();
                PyUnicode_InternInPlace(&s);
                o = nb::steal(s);
            }
            names.push_back(o);
            shown.push_back(nb::cast<std::string>(nb::str(o)));
        }
        documents = docs;
    }
    int32_t column(int32_t c) const {
        require(c >= 0 && size_t(c) < names.size(), "column");
        return c;
    }
    void num_slot(int32_t c) { num_slots.push_back(column(c)), ++p.n_num; }
    void text_slot(int32_t c, bool lowercase, nb::object strip) {
        text_slots.push_back({column(c), lowercase, strip});
        ++p.n_text;
    }

    // keys: str, int, float; codes: their codes. special: none, row_none, nan,
    // unknown. limit: codes must be below it.
    static CategoryTable table(nb::list keys, Ints codes, Ints special, int32_t limit) {
        require(nb::len(keys) == codes.size() && special.size() == 4, "category table");
        CategoryTable t;
        std::vector<nb::object> keep;
        auto ok = [&](int32_t c) {
            require(c >= kUnknownError && c < limit, "category code");
            return c;
        };
        for (size_t i = 0; i < codes.size(); ++i) {
            nb::handle k = keys[i];
            const int32_t c = ok(codes.data()[i]);
            if (PyUnicode_Check(k.ptr())) {
                const int32_t id = t.strings.get_or_insert(utf8(k.ptr(), keep));
                if (size_t(id) == t.string_codes.size())
                    t.string_codes.push_back(c);
                else
                    t.string_codes[id] = c;
            } else if (PyLong_Check(k.ptr())) {
                t.numbers.insert(key_of(nb::cast<int64_t>(k)), c);
            } else {
                t.numbers.insert(key_of(nb::cast<double>(k)), c);
            }
        }
        t.none_code = ok(special.data()[0]);
        t.row_none_code = ok(special.data()[1]);
        t.nan_code = ok(special.data()[2]);
        t.unknown_code = ok(special.data()[3]);
        return t;
    }
    void cat_slot(int32_t c, nb::list keys, Ints codes, Ints special, int32_t limit) {
        require(p.n_codes == p.n_cat, "category slots come before operations");
        cat_slots.push_back({column(c), table(keys, codes, special, limit)});
        limits_.push_back(limit);
        ++p.n_cat;
        ++p.n_codes;
    }

    // Operations --------------------------------------------------------------

    Op &add(OpKind kind) {
        require(!ready, "already complete");
        p.ops.emplace_back();
        p.ops.back().kind = kind;
        return p.ops.back();
    }
    int32_t dense_out(Op &op, int32_t n) {
        require(n >= 0 && n < (1 << 28), "size");
        op.n = n;
        op.out = p.dense_size;
        p.dense_size += (n + kAlignDoubles - 1) / kAlignDoubles * kAlignDoubles;
        dense_n_.push_back({op.out, n});
        return op.out;
    }
    void dense_in(int32_t reg, int32_t n) const {
        for (auto &r : dense_n_)
            if (r.first == reg && r.second == n) return;
        require(false, "dense register");
    }
    int32_t sparse_out(Op &op, int32_t n) {
        require(n >= 0, "size");
        op.n = n;
        op.out = p.n_sparse++;
        sparse_n_.push_back(n);
        return op.out;
    }
    void sparse_in(int32_t reg, int32_t n) const {
        require(reg >= 0 && size_t(reg) < sparse_n_.size() && sparse_n_[reg] == n,
                "sparse register");
    }
    static void below(const std::vector<int32_t> &v, int32_t limit, int32_t low = 0) {
        for (int32_t i : v) require(i >= low && i < limit, "index");
    }

    int32_t gather(Ints slots) {
        Op &op = add(OpKind::gather);
        op.ia = vec(slots);
        below(op.ia, p.n_num);
        return dense_out(op, int32_t(op.ia.size()));
    }
    int32_t impute(int32_t in, Doubles fill, double missing, bool check_nan) {
        Op &op = add(OpKind::impute);
        op.a = vec(fill);
        op.lo = missing;
        op.check_nan = check_nan;
        op.in = in;
        dense_in(in, int32_t(op.a.size()));
        return dense_out(op, int32_t(op.a.size()));
    }
    int32_t indicator(int32_t in, int32_t n_in, Ints features, double missing) {
        Op &op = add(OpKind::indicator);
        op.ia = vec(features);
        op.lo = missing;
        op.in = in;
        dense_in(in, n_in);
        below(op.ia, n_in);
        return dense_out(op, int32_t(op.ia.size()));
    }
    int32_t center_scale(int32_t in, int32_t n, Doubles center, Doubles scale, bool clip,
                         double lo, double hi) {
        Op &op = add(OpKind::center_scale);
        op.a = vec(center);
        op.b = plain(scale);
        op.flag = !op.a.empty();
        op.flag2 = !op.b.empty();
        require((!op.flag || op.a.size() == size_t(n)) && (!op.flag2 || op.b.size() == size_t(n)),
                "scaler");
        op.mode = clip;
        op.lo = lo;
        op.hi = hi;
        op.in = in;
        dense_in(in, n);
        return dense_out(op, n);
    }
    int32_t scale_shift(int32_t in, Doubles scale, Doubles shift, bool clip, double lo, double hi) {
        Op &op = add(OpKind::scale_shift);
        op.a = vec(scale);
        op.b = plain(shift);
        require(op.a.size() == op.b.size(), "scaler");
        op.flag = clip;
        op.lo = lo;
        op.hi = hi;
        op.in = in;
        dense_in(in, int32_t(op.a.size()));
        return dense_out(op, int32_t(op.a.size()));
    }
    int32_t select(int32_t in, int32_t n_in, Ints columns) {
        Op &op = add(OpKind::select);
        op.ia = vec(columns);
        op.in = in;
        dense_in(in, n_in);
        below(op.ia, n_in);
        return dense_out(op, int32_t(op.ia.size()));
    }
    // Encodes dense values; returns the first of the new code slots.
    int32_t encode(int32_t in, nb::list tables, int32_t limit) {
        Op &op = add(OpKind::encode);
        for (nb::handle t : tables) {
            nb::list a = nb::cast<nb::list>(t);
            require(nb::len(a) == 3, "category table");
            op.tables.push_back(table(nb::cast<nb::list>(a[0]), nb::cast<Ints>(a[1]),
                                      nb::cast<Ints>(a[2]), limit));
            limits_.push_back(limit);
        }
        op.in = in;
        op.n = int32_t(op.tables.size());
        dense_in(in, op.n);
        op.mode = p.n_codes;
        p.n_codes += op.n;
        return op.mode;
    }
    void codes_in(const std::vector<int32_t> &slots, int32_t n) const {
        below(slots, p.n_codes);
        for (int32_t s : slots) require(limits_[s] <= n, "code range");
    }
    int32_t onehot(Ints slots, int32_t n, bool sparse) {
        Op &op = add(sparse ? OpKind::onehot_sparse : OpKind::onehot);
        op.ia = vec(slots);
        codes_in(op.ia, n);
        return sparse ? sparse_out(op, n) : dense_out(op, n);
    }
    int32_t ordinal(Ints slots, Doubles values) {
        Op &op = add(OpKind::ordinal);
        op.ia = vec(slots);
        op.a = vec(values);
        codes_in(op.ia, int32_t(op.a.size()));
        return dense_out(op, int32_t(op.ia.size()));
    }
    int32_t count(int32_t slot, nb::list terms, Ints index, int32_t n, bool binary, int mode,
                  int min_n, int max_n, int min_cps, nb::object stop_words) {
        Op &op = add(OpKind::count);
        require(slot >= 0 && slot < p.n_text, "text slot");
        require(nb::len(terms) == index.size(), "vocabulary");
        require(mode >= kWord && mode <= kCharWb && min_n >= 1 && max_n >= min_n && min_cps >= 1,
                "analyzer");
        op.in = slot;
        op.ia = vec(index);
        below(op.ia, n);
        op.flag = binary;
        op.vocab.reset(new StringTable);
        std::vector<nb::object> keep;
        for (nb::handle t : terms) {
            const size_t before = op.vocab->size();
            op.vocab->get_or_insert(utf8(t.ptr(), keep));
            require(op.vocab->size() == before + 1, "vocabulary");
        }
        op.spec.mode = mode;
        op.spec.min_n = min_n;
        op.spec.max_n = max_n;
        op.spec.min_cps = min_cps;
        op.spec.words = word_chars();
        op.spec.spaces = space_chars();
        if (!stop_words.is_none()) {
            op.stop.reset(new StringTable);
            for (nb::handle t : nb::cast<nb::list>(stop_words))
                op.stop->get_or_insert(utf8(t.ptr(), keep));
            op.spec.stop = op.stop.get();
        }
        return sparse_out(op, n);
    }
    int32_t tfidf(int32_t in, int32_t n, Doubles idf, bool sublinear, int norm, bool fused) {
        Op &op = add(OpKind::tfidf);
        op.a = vec(idf);
        op.flag = sublinear;
        op.flag2 = !op.a.empty();
        op.mode = norm;
        op.fused = fused;
        require(!op.flag2 || op.a.size() == size_t(n), "idf");
        op.in = in;
        sparse_in(in, n);
        return sparse_out(op, n);
    }
    int32_t scale_sparse(int32_t in, Doubles scale, bool clip, double lo, double hi) {
        Op &op = add(OpKind::scale_sparse);
        op.a = vec(scale);
        op.flag = clip;
        op.lo = lo;
        op.hi = hi;
        op.in = in;
        sparse_in(in, int32_t(op.a.size()));
        return sparse_out(op, int32_t(op.a.size()));
    }
    // index[i]: new position of feature i, or -1.
    int32_t select_sparse(int32_t in, Ints index, int32_t n) {
        Op &op = add(OpKind::select_sparse);
        op.ia = vec(index);
        below(op.ia, n, -1);
        op.in = in;
        sparse_in(in, int32_t(op.ia.size()));
        return sparse_out(op, n);
    }
    // parts: triples (is_sparse, register, n), flattened.
    int32_t stack(Ints parts, bool sparse) {
        Op &op = add(sparse ? OpKind::stack_sparse : OpKind::stack);
        require(parts.size() % 3 == 0, "stack");
        int64_t at = 0;
        for (size_t i = 0; i < parts.size(); i += 3) {
            Part q{parts.data()[i] != 0, parts.data()[i + 1], int32_t(at), parts.data()[i + 2]};
            q.sparse ? sparse_in(q.reg, q.n) : dense_in(q.reg, q.n);
            op.parts.push_back(q);
            at += q.n;
            require(at < (int64_t(1) << 31), "size");
        }
        return sparse ? sparse_out(op, int32_t(at)) : dense_out(op, int32_t(at));
    }

    // Models ------------------------------------------------------------------

    void model(int32_t n_raw) {
        require(n_raw >= 1 && n_raw < (1 << 24) && p.n_raw == 0, "model outputs");
        p.n_raw = n_raw;
    }
    // coef_t: coef.T flattened, by feature (c_order) or by output.
    void linear(int32_t in, int32_t n, bool sparse, Doubles coef_t, bool c_order,
                Doubles intercept, bool fused) {
        model(int32_t(intercept.size()));
        Op &op = add(sparse ? OpKind::linear_sparse : OpKind::linear);
        op.a = vec(coef_t);
        op.b = plain(intercept);
        op.c_order = c_order;
        op.fused = fused;
        require(op.a.size() == size_t(n) * op.b.size() && (c_order || !sparse), "coefficients");
        op.in = in;
        op.n = n;
        sparse ? sparse_in(in, n) : dense_in(in, n);
    }
    // One row of trees per node, all trees back to back in preorder.
    void forest(int32_t in, int32_t n, bool sparse, Doubles threshold, Ints feature, Ints right,
                Ints nan_left, Ints roots, Doubles values, int32_t width, Doubles init,
                bool as_float32, int32_t divide, bool check_nan, double fused_scale) {
        model(int32_t(init.size()));
        Op &op = add(sparse ? OpKind::forest_sparse : OpKind::forest);
        Forest &f = op.forest;
        const size_t m = threshold.size();
        require(m < kNanLeft && feature.size() == m && right.size() == m && nan_left.size() == m,
                "trees");
        require(width >= 1 && values.size() % width == 0 && (width == 1 || width == p.n_raw),
                "tree values");
        const size_t n_leaves = values.size() / width;
        f.nodes.resize(m);
        f.roots.assign(roots.data(), roots.data() + roots.size());
        for (size_t t = 0; t < f.roots.size(); ++t) {
            const size_t a = f.roots[t], b = t + 1 < f.roots.size() ? f.roots[t + 1] : m;
            require(a < b && b <= m && (t || a == 0), "tree roots");
            for (size_t i = a; i < b; ++i) {
                TreeNode &q = f.nodes[i];
                q.threshold = threshold.data()[i];
                q.feature = feature.data()[i];
                if (q.feature < 0) {
                    require(size_t(~q.feature) < n_leaves, "tree leaf");
                    continue;
                }
                const int32_t r = right.data()[i];
                // Children always lie further on, so every walk ends.
                require(q.feature < n && r > int64_t(i) + 1 && size_t(r) < b, "tree node");
                q.right = uint32_t(r) | (nan_left.data()[i] ? kNanLeft : 0);
            }
            require(f.nodes[b - 1].feature < 0, "tree end");
        }
        f.values = plain(values);
        require(fused_scale == 0 || width == 1, "tree values");
        f.width = width;
        f.scale = fused_scale;
        op.b = plain(init);
        op.flag = as_float32;
        op.mode = divide;
        op.check_nan = check_nan;
        op.in = in;
        op.n = n;
        sparse ? sparse_in(in, n) : dense_in(in, n);
        if (sparse) p.wide_size = std::max(p.wide_size, n);
    }
    void finish_model(int post, int label, int32_t n_proba, bool regressor) {
        require(p.n_raw > 0 && post >= 0 && post <= int(Post::exp) && label >= 0 &&
                    label <= int(Label::nonnegative),
                "model output");
        const Post q = Post(post);
        const bool two = q == Post::expit || q == Post::expit_twice ||
                         (q == Post::huber && p.n_raw == 1);
        require(n_proba == 0 || n_proba == (two ? 2 : p.n_raw), "probabilities");
        require((q != Post::exp && !two) || p.n_raw == 1, "model output");
        p.post = q;
        p.label = Label(label);
        p.n_proba = n_proba;
        p.regressor = regressor;
        ready = true;
    }
    void finish_features(int32_t reg, int32_t n, bool sparse) {
        sparse ? sparse_in(reg, n) : dense_in(reg, n);
        p.out_reg = reg;
        p.out_n = n;
        p.out_sparse = sparse;
        ready = true;
    }

    // Reading Python values -----------------------------------------------------

    static double number(PyObject *v) {
        if (PyFloat_CheckExact(v)) return PyFloat_AS_DOUBLE(v);
        if (v == Py_None) return std::numeric_limits<double>::quiet_NaN();
        const double d = PyFloat_AsDouble(v);
        if (d == -1.0 && PyErr_Occurred()) throw nb::python_error();
        return d;
    }

    int32_t category(const CatSlot &s, PyObject *v, bool lone_row,
                     std::vector<nb::object> &keep) const {
        const CategoryTable &t = s.table;
        int32_t c;
        if (PyUnicode_Check(v)) {
            c = t.of(utf8(v, keep));
        } else if (v == Py_None) {
            c = lone_row ? t.row_none_code : t.none_code;
        } else if (PyFloat_Check(v)) {
            c = t.of(PyFloat_AS_DOUBLE(v));
        } else if (PyLong_Check(v)) {  // int and bool
            int overflow;
            const long long i = PyLong_AsLongLongAndOverflow(v, &overflow);
            if (i == -1 && PyErr_Occurred()) throw nb::python_error();
            c = overflow ? t.unknown_code : t.of(key_of(int64_t(i)));
        } else if (PyIndex_Check(v)) {  // NumPy integers
            nb::object i = nb::steal(PyNumber_Index(v));
            if (!i.is_valid()) throw nb::python_error();
            return category(s, i.ptr(), lone_row, keep);
        } else if (PyNumber_Check(v)) {  // NumPy floats and bools
            c = t.of(number(v));
        } else {
            throw nb::type_error(("column " + shown[s.column] + ": a category must be a string, "
                                  "a number, None or NaN, not " + Py_TYPE(v)->tp_name).c_str());
        }
        if (c == kUnknownError) unknown_value(v, shown[s.column]);
        return c;
    }

    // Reads a document. Text that needs Python for lowercasing or accent
    // stripping is handled here; ASCII text is lowercased later (lower = 1).
    std::string_view document(const TextSlot &s, PyObject *v, uint8_t &lower,
                              std::vector<nb::object> &keep) const {
        if (!PyUnicode_Check(v)) {
            const bool nan = PyFloat_Check(v) && std::isnan(PyFloat_AS_DOUBLE(v));
            const std::string where = "column " + shown[s.column] + ": ";
            if (nan) throw nb::value_error((where + "np.nan is an invalid document").c_str());
            throw nb::type_error((where + "a document must be a str, not " +
                                  Py_TYPE(v)->tp_name).c_str());
        }
        lower = 0;
        if (PyUnicode_IS_ASCII(v)) {
            lower = s.lowercase;
            return utf8(v, keep);
        }
        nb::object o = nb::borrow(v);
        if (s.lowercase) o = o.attr("lower")();
        if (!s.strip.is_none()) o = s.strip(o);
        const std::string_view r = utf8(o.ptr(), keep);
        keep.push_back(o);
        return r;
    }

    // One value per input column of a row given as dict, sequence or str.
    template <class F>
    void read_row(nb::handle row, F &&with_column) const {
        PyObject *r = row.ptr();
        if (documents) {
            with_column([&](int32_t) { return nb::borrow(row); });
        } else if (PyDict_Check(r)) {
            with_column([&](int32_t c) {
                PyObject *v;
#if PY_VERSION_HEX >= 0x030D0000
                PyDict_GetItemRef(r, names[c].ptr(), &v);
#else
                v = PyDict_GetItemWithError(r, names[c].ptr());
                Py_XINCREF(v);
#endif
                if (!v) {
                    if (PyErr_Occurred()) throw nb::python_error();
                    throw nb::key_error(("columns are missing: " + shown[c]).c_str());
                }
                return nb::steal(v);
            });
        } else if (PyTuple_Check(r) || PyList_Check(r)) {
            if (size_t(PySequence_Size(r)) != names.size())
                throw nb::value_error(("a row has " + std::to_string(PySequence_Size(r)) +
                                       " values, but the pipeline expects " +
                                       std::to_string(names.size()))
                                          .c_str());
            with_column([&](int32_t c) {
                nb::object o = nb::steal(PySequence_GetItem(r, c));
                if (!o.is_valid()) throw nb::python_error();
                return o;
            });
        } else {
            nb::object o = nb::steal(PySequence_Tuple(r));
            if (!o.is_valid()) throw nb::python_error();
            if (PyUnicode_Check(r)) throw nb::type_error("a row must be a dict, tuple or list");
            read_row(o, with_column);
        }
    }

    struct Held {  // returns the scratch space even when a value is rejected
        const Program &p;
        std::unique_ptr<Scratch> s;
        explicit Held(const Program &q) : p(q), s(q.acquire()) {}
        ~Held() { p.release(std::move(s)); }
    };

    template <class Use>
    nb::object one(nb::handle row, Program::Want want, Use &&use) const {
        require(ready, "not complete");
        std::vector<nb::object> keep;
        Held h(p);
        Scratch &sc = *h.s;
        read_row(row, [&](auto &&get) {
            for (size_t i = 0; i < num_slots.size(); ++i)
                sc.in_num[i] = number(get(num_slots[i]).ptr());
            for (size_t i = 0; i < cat_slots.size(); ++i)
                sc.in_cat[i] = category(cat_slots[i], get(cat_slots[i].column).ptr(), true, keep);
            for (size_t i = 0; i < text_slots.size(); ++i) {
                nb::object o = get(text_slots[i].column);
                sc.in_text[i] = document(text_slots[i], o.ptr(), sc.in_lower[i], keep);
                if (!PyTuple_Check(row.ptr())) keep.push_back(o);
            }
        });
        p.run({sc.in_num.data(), sc.in_cat.data(), sc.in_text.data(), sc.in_lower.data()}, sc,
              want);
        return use(sc);
    }

    static nb::object floats(const double *v, int32_t n) {
        nb::object l = nb::steal(PyList_New(n));
        if (!l.is_valid()) throw nb::python_error();
        for (int32_t i = 0; i < n; ++i) {
            PyObject *f = PyFloat_FromDouble(v[i]);
            if (!f) throw nb::python_error();
            PyList_SET_ITEM(l.ptr(), i, f);
        }
        return l;
    }

    nb::object proba_one(nb::handle row) const {
        return one(row, Program::want_proba,
                   [&](Scratch &s) { return floats(s.proba.data(), p.n_proba); });
    }
    nb::object decision_one(nb::handle row) const {
        return one(row, Program::want_raw, [&](Scratch &s) -> nb::object {
            if (p.n_raw == 1) return nb::float_(s.raw[0]);
            return floats(s.raw.data(), p.n_raw);
        });
    }
    // The value of a regressor, or the class of a classifier.
    nb::object predict_one(nb::handle row) const {
        return one(row, Program::want_label, [&](Scratch &s) -> nb::object {
            if (p.regressor) return nb::float_(s.raw[0]);
            return nb::borrow(classes[p.label_index(s)]);
        });
    }

    // Batches -------------------------------------------------------------------

    // num: rows x numeric slots. cats, texts: one list per slot. what: 0 raw,
    // 1 probabilities, 2 class index, 3 features.
    nb::object batch(Matrix num, nb::list cats, nb::list texts, int64_t rows, int what,
                     int threads) const {
        require(ready, "not complete");
        require(rows >= 0 && num.shape(0) == size_t(rows) && num.shape(1) == size_t(p.n_num) &&
                    nb::len(cats) == size_t(p.n_cat) && nb::len(texts) == size_t(p.n_text),
                "batch shape");
        const size_t n = size_t(rows);
        std::vector<nb::object> keep;
        std::vector<int32_t> codes(n * p.n_cat + 1);
        std::vector<std::string_view> docs(n * p.n_text + 1);
        std::vector<uint8_t> lower(n * p.n_text + 1);
        auto items = [&](nb::handle l) {
            nb::object t = nb::steal(PySequence_Tuple(l.ptr()));
            if (!t.is_valid()) throw nb::python_error();
            require(size_t(PyTuple_GET_SIZE(t.ptr())) == n, "batch shape");
            keep.push_back(t);
            return t.ptr();
        };
        for (int32_t c = 0; c < p.n_cat; ++c) {
            PyObject *t = items(cats[c]);
            for (size_t i = 0; i < n; ++i)
                codes[i * p.n_cat + c] =
                    category(cat_slots[c], PyTuple_GET_ITEM(t, i), false, keep);
        }
        for (int32_t c = 0; c < p.n_text; ++c) {
            PyObject *t = items(texts[c]);
            for (size_t i = 0; i < n; ++i)
                docs[i * p.n_text + c] = document(text_slots[c], PyTuple_GET_ITEM(t, i),
                                                  lower[i * p.n_text + c], keep);
        }

        const Program::Want want = what == 0   ? Program::want_raw
                                   : what == 1 ? Program::want_proba
                                   : what == 2 ? Program::want_label
                                               : Program::want_features;
        const size_t width = what == 0   ? p.n_raw
                             : what == 1 ? p.n_proba
                             : what == 2 ? 1
                                         : p.out_n;
        double *res = new double[n * width + 1]();
        nb::capsule owner(res, [](void *q) noexcept { delete[] static_cast<double *>(q); });
        const double *x = num.data();
        std::atomic<size_t> next{0};
        std::mutex err_mutex;
        std::exception_ptr err;
        size_t err_row = n;
        auto work = [&] {
            constexpr size_t kBlock = 64;
            Held h(p);
            for (;;) {
                const size_t a = next.fetch_add(kBlock);
                if (a >= n) return;
                for (size_t i = a; i < std::min(n, a + kBlock); ++i) {
                    try {
                        Scratch &sc = *h.s;
                        p.run({x + i * p.n_num, codes.data() + i * p.n_cat,
                               docs.data() + i * p.n_text, lower.data() + i * p.n_text},
                              sc, want);
                        double *o = res + i * width;
                        if (what == 0) std::copy_n(sc.raw.data(), width, o);
                        else if (what == 1) std::copy_n(sc.proba.data(), width, o);
                        else if (what == 2) *o = p.regressor ? sc.raw[0] : p.label_index(sc);
                        else if (!p.out_sparse) std::copy_n(sc.d.data() + p.out_reg, width, o);
                        else {
                            const SparseRow &r = sc.s[p.out_reg];
                            for (size_t j = 0; j < r.idx.size(); ++j) o[r.idx[j]] = r.val[j];
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> g(err_mutex);
                        if (i < err_row) err_row = i, err = std::current_exception();
                        next = n;
                        return;
                    }
                }
            }
        };
        {
            nb::gil_scoped_release nogil;
            const size_t blocks = (n + 63) / 64;
            const size_t t = std::min<size_t>(std::max(threads, 1), std::max<size_t>(blocks, 1));
            std::vector<std::thread> pool;
            try {
                for (size_t k = 1; k < t; ++k) pool.emplace_back(work);
            } catch (const std::system_error &) {
                // Fewer threads than asked for: the rest share the work.
            }
            work();
            for (std::thread &q : pool) q.join();
        }
        if (err) std::rethrow_exception(err);
        return nb::cast(nb::ndarray<nb::numpy, double>(res, {n, width}, owner));
    }

    nb::list classes;  // Python values of the class labels

private:
    std::vector<std::pair<int32_t, int32_t>> dense_n_;  // register, size
    std::vector<int32_t> sparse_n_, limits_;
};

static NumpyLoop loop_of(nb::handle ufunc) {
    if (std::strcmp(Py_TYPE(ufunc.ptr())->tp_name, "numpy.ufunc") != 0)
        throw nb::type_error("expected a NumPy ufunc");
    auto *u = reinterpret_cast<PyUFuncObject *>(ufunc.ptr());
    for (int i = 0; i < u->ntypes; ++i) {
        bool all = true;
        for (int j = 0; j < u->nargs; ++j) all &= u->types[i * u->nargs + j] == NPY_DOUBLE;
        if (all)
            return {reinterpret_cast<decltype(NumpyLoop::fn)>(u->functions[i]),
                    u->data ? const_cast<void *>(u->data[i]) : nullptr};
    }
    throw nb::type_error("this NumPy has no float64 loop for a function rowfast needs");
}

}  // namespace rowfast

NB_MODULE(_core, m) {
    using namespace rowfast;
    static WordTable words, spaces;
    words.fill([](uint32_t c) { return Py_UNICODE_ISALNUM(c) || c == '_'; });
    spaces.fill([](uint32_t c) { return Py_UNICODE_ISSPACE(c); });
    word_chars() = &words;
    space_chars() = &spaces;

    nb::object np = nb::module_::import_("numpy");
    numpy_loops().exp = loop_of(np.attr("exp"));
    numpy_loops().log = loop_of(np.attr("log"));
    numpy_loops().add = loop_of(np.attr("add"));
    numpy_loops().matmul = loop_of(np.attr("matmul"));

    m.def("dot", [](Doubles a, Doubles b, bool fused) {
        require(a.size() == b.size(), "sizes");
        return fused ? dot<true>(a.data(), b.data(), a.size())
                     : dot<false>(a.data(), b.data(), a.size());
    });

    m.def("expit", [](double v) { return rowfast::expit(v); });

    nb::class_<Core>(m, "Core")
        .def(nb::init<>())
        .def("set_columns", &Core::set_columns)
        .def("num_slot", &Core::num_slot)
        .def("cat_slot", &Core::cat_slot)
        .def("text_slot", &Core::text_slot, "column"_a, "lowercase"_a, "strip"_a.none())
        .def("gather", &Core::gather)
        .def("impute", &Core::impute)
        .def("indicator", &Core::indicator)
        .def("center_scale", &Core::center_scale)
        .def("scale_shift", &Core::scale_shift)
        .def("select", &Core::select)
        .def("encode", &Core::encode)
        .def("onehot", &Core::onehot)
        .def("ordinal", &Core::ordinal)
        .def("count", &Core::count, "slot"_a, "terms"_a, "index"_a, "n"_a, "binary"_a, "mode"_a,
             "min_n"_a, "max_n"_a, "min_cps"_a, "stop_words"_a.none())
        .def("tfidf", &Core::tfidf)
        .def("scale_sparse", &Core::scale_sparse)
        .def("select_sparse", &Core::select_sparse)
        .def("stack", &Core::stack)
        .def("linear", &Core::linear)
        .def("forest", &Core::forest)
        .def("finish_model", &Core::finish_model)
        .def("finish_features", &Core::finish_features)
        .def("set_classes",
             [](Core &c, nb::list labels) {
                 require(c.ready && !c.p.regressor &&
                             nb::len(labels) >= size_t(std::max(c.p.n_raw, 2)),
                         "classes");
                 c.classes = labels;
             })
        .def("use_scipy_expit",
             [](Core &c, nb::object ufunc) {
                 numpy_loops().expit = loop_of(ufunc);
                 c.p.scipy_expit = true;
             })
        .def("batch", &Core::batch)
        .def("proba_one", &Core::proba_one)
        .def("decision_one", &Core::decision_one)
        .def("predict_one", &Core::predict_one);
}
