// Feature generation: scikit-learn's "word", "char" and "char_wb" analyzers, applied to
// an already decoded and preprocessed document (valid UTF-8).
//
// "char" (CountVectorizer._char_ngrams): runs of two or more whitespace
// characters (re's \s\s+, i.e. Py_UNICODE_ISSPACE) become one space; a single
// whitespace character is kept as it is. Then every substring of n code
// points, for n in [min_n, max_n], unigrams first, each order by position.
//
// "char_wb" (CountVectorizer._char_wb_ngrams): each maximal run of
// non-whitespace characters (str.split()) is padded with one space on both
// sides; for each n, the n-grams of the padded word by position, where a
// word no longer than n contributes itself once and ends the n loop.
//
// "word": the default-pattern tokens, stop words removed, then n-grams of
// consecutive tokens joined by single spaces (CountVectorizer._word_ngrams).
//
// Features are emitted in scikit-learn's order, as views into the document or
// into scratch buffers that stay valid until the next call.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "tokenize.hpp"
#include "vocab.hpp"

namespace rowfast {

enum AnalyzerMode : int { kWord = 0, kChar = 1, kCharWb = 2 };

struct AnalyzerSpec {
    int mode = kWord;
    int min_n = 1, max_n = 1;
    int min_cps = 2;  // shortest token, word mode only
    const WordTable *words = nullptr;   // \w (word mode)
    const WordTable *spaces = nullptr;  // \s / str.isspace (char modes)
    const StringTable *stop = nullptr;  // word mode only
};

// Decodes the code point at p[i] (valid UTF-8); sets len to its byte length.
inline uint32_t decode_utf8(const unsigned char *p, size_t i, size_t &len) {
    const unsigned char b = p[i];
    if (b < 0x80) {
        len = 1;
        return b;
    }
    if (b < 0xE0) {
        len = 2;
        return (uint32_t(b & 0x1F) << 6) | (p[i + 1] & 0x3F);
    }
    if (b < 0xF0) {
        len = 3;
        return (uint32_t(b & 0x0F) << 12) | (uint32_t(p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
    }
    len = 4;
    return (uint32_t(b & 0x07) << 18) | (uint32_t(p[i + 1] & 0x3F) << 12) |
           (uint32_t(p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
}

// Working memory of an Analyzer, kept between documents.
struct AnalyzerBuffers {
    std::vector<std::string_view> toks;
    std::string buf;
    std::vector<uint32_t> off;
};

class Analyzer {
public:
    Analyzer(const AnalyzerSpec &spec, AnalyzerBuffers &b)
        : s_(spec), toks_(b.toks), buf_(b.buf), off_(b.off) {}

    const AnalyzerSpec &spec() const { return s_; }

    // Calls emit(std::string_view) for every feature of d, in order.
    template <class Emit>
    void run(std::string_view d, Emit &&emit) {
        switch (s_.mode) {
            case kChar:
                char_ngrams(d, emit);
                break;
            case kCharWb:
                char_wb_ngrams(d, emit);
                break;
            default:
                word_ngrams(d, emit);
                break;
        }
    }

    // Word mode: the tokens of d after stop-word removal (views into d).
    const std::vector<std::string_view> &tokens(std::string_view d) {
        toks_.clear();
        tokenize_default(*s_.words, d.data(), d.size(), toks_, size_t(s_.min_cps));
        if (s_.stop) {
            size_t k = 0;
            for (auto t : toks_)
                if (s_.stop->find(t) < 0) toks_[k++] = t;
            toks_.resize(k);
        }
        return toks_;
    }

private:
    template <class Emit>
    void word_ngrams(std::string_view d, Emit &emit) {
        const std::vector<std::string_view> &T = tokens(d);
        const long long n_tok = static_cast<long long>(T.size());
        long long lo = s_.min_n;
        if (s_.min_n == 1) {
            for (auto t : T) emit(t);
            lo = 2;
        }
        const long long hi = std::min<long long>(s_.max_n, n_tok);
        for (long long n = lo; n <= hi; ++n) {
            for (long long i = 0; i + n <= n_tok; ++i) {
                buf_.assign(T[i].data(), T[i].size());
                for (long long k = 1; k < n; ++k) {
                    buf_.push_back(' ');
                    buf_.append(T[i + k].data(), T[i + k].size());
                }
                emit(std::string_view(buf_));
            }
        }
    }

    // Code-point offsets of buf_ into off_ (off_.size() == code points + 1).
    void index_buf() {
        off_.clear();
        const unsigned char *p = reinterpret_cast<const unsigned char *>(buf_.data());
        const size_t n = buf_.size();
        for (size_t i = 0; i < n;) {
            off_.push_back(static_cast<uint32_t>(i));
            size_t len;
            decode_utf8(p, i, len);
            i += len;
        }
        off_.push_back(static_cast<uint32_t>(n));
    }

    template <class Emit>
    void char_ngrams(std::string_view d, Emit &emit) {
        // Whitespace normalization: \s\s+ -> " ".
        const unsigned char *p = reinterpret_cast<const unsigned char *>(d.data());
        const size_t n = d.size();
        buf_.clear();
        off_.clear();
        size_t i = 0;
        while (i < n) {
            size_t len;
            const uint32_t cp = decode_utf8(p, i, len);
            if (!s_.spaces->test(cp)) {
                // Copy the whole run of non-space characters at once.
                size_t j = i + len;
                const size_t base = buf_.size();
                off_.push_back(static_cast<uint32_t>(base));
                while (j < n) {
                    size_t l2;
                    const uint32_t c2 = decode_utf8(p, j, l2);
                    if (s_.spaces->test(c2)) break;
                    off_.push_back(static_cast<uint32_t>(base + (j - i)));
                    j += l2;
                }
                buf_.append(d.data() + i, j - i);
                i = j;
                continue;
            }
            size_t j = i + len;
            size_t run = 1;
            while (j < n) {
                size_t l2;
                const uint32_t c2 = decode_utf8(p, j, l2);
                if (!s_.spaces->test(c2)) break;
                j += l2;
                ++run;
            }
            off_.push_back(static_cast<uint32_t>(buf_.size()));
            if (run >= 2)
                buf_.push_back(' ');
            else
                buf_.append(d.data() + i, len);
            i = j;
        }
        off_.push_back(static_cast<uint32_t>(buf_.size()));

        const long long L = static_cast<long long>(off_.size()) - 1;
        const char *b = buf_.data();
        long long lo = s_.min_n;
        if (s_.min_n == 1) {
            for (long long k = 0; k < L; ++k)
                emit(std::string_view(b + off_[k], off_[k + 1] - off_[k]));
            lo = 2;
        }
        const long long hi = std::min<long long>(s_.max_n, L);
        for (long long m = lo; m <= hi; ++m)
            for (long long k = 0; k + m <= L; ++k)
                emit(std::string_view(b + off_[k], off_[k + m] - off_[k]));
    }

    template <class Emit>
    void char_wb_ngrams(std::string_view d, Emit &emit) {
        const unsigned char *p = reinterpret_cast<const unsigned char *>(d.data());
        const size_t n = d.size();
        size_t i = 0;
        while (i < n) {
            size_t len;
            uint32_t cp = decode_utf8(p, i, len);
            if (s_.spaces->test(cp)) {
                i += len;
                continue;
            }
            const size_t start = i;
            i += len;
            while (i < n) {
                cp = decode_utf8(p, i, len);
                if (s_.spaces->test(cp)) break;
                i += len;
            }
            // w = " " + word + " "
            buf_.assign(1, ' ');
            buf_.append(d.data() + start, i - start);
            buf_.push_back(' ');
            index_buf();
            const long long w_len = static_cast<long long>(off_.size()) - 1;
            const char *b = buf_.data();
            auto slice = [&](long long a, long long m) {
                const long long e = std::min(a + m, w_len);
                return std::string_view(b + off_[a], off_[e] - off_[a]);
            };
            for (long long m = s_.min_n; m <= s_.max_n; ++m) {
                long long offset = 0;
                emit(slice(offset, m));
                while (offset + m < w_len) {
                    ++offset;
                    emit(slice(offset, m));
                }
                if (offset == 0) break;  // a short word counts only once
            }
        }
    }

    const AnalyzerSpec &s_;
    std::vector<std::string_view> &toks_;
    std::string &buf_;
    std::vector<uint32_t> &off_;
};

}  // namespace rowfast
