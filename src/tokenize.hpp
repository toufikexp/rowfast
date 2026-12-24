// Tokenizer equivalent to Python's re.findall(r"(?u)\b\w\w+\b", doc), or to
// r"(?u)\b\w+\b" when min_cps is 1.
//
// With a str pattern, Python's \w is Py_UNICODE_ISALNUM(ch) || ch == '_' and
// \b is a \w/\W transition, so the matches are exactly the maximal runs of
// word characters that are at least min_cps code points long. The word-character
// table is filled from the running interpreter's Unicode database at import
// (see core.cpp), so classification always agrees with the installed Python.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace rowfast {

class WordTable {
public:
    static constexpr uint32_t kMaxCp = 0x110000;

    template <class Pred>
    void fill(Pred is_word) {
        bits_.assign(kMaxCp / 64, 0);
        for (uint32_t c = 0; c < kMaxCp; ++c)
            if (is_word(c)) bits_[c >> 6] |= uint64_t(1) << (c & 63);
        for (uint32_t c = 0; c < 128; ++c) ascii_[c] = test(c);
    }

    bool test(uint32_t c) const { return (bits_[c >> 6] >> (c & 63)) & 1; }
    bool ascii(unsigned char c) const { return ascii_[c]; }

private:
    std::vector<uint64_t> bits_;
    bool ascii_[128] = {};
};

// Appends the default-pattern tokens of a valid UTF-8 buffer to out.
inline void tokenize_default(const WordTable &wt, const char *s, size_t n,
                             std::vector<std::string_view> &out, size_t min_cps = 2) {
    const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
    size_t i = 0;
    size_t run_start = 0;
    size_t run_cps = 0;  // code points in the current word run
    while (i < n) {
        unsigned char b = p[i];
        bool word;
        size_t len;
        if (b < 0x80) {
            word = wt.ascii(b);
            len = 1;
        } else {
            uint32_t cp;
            if (b < 0xE0) {
                cp = (uint32_t(b & 0x1F) << 6) | (p[i + 1] & 0x3F);
                len = 2;
            } else if (b < 0xF0) {
                cp = (uint32_t(b & 0x0F) << 12) | (uint32_t(p[i + 1] & 0x3F) << 6) |
                     (p[i + 2] & 0x3F);
                len = 3;
            } else {
                cp = (uint32_t(b & 0x07) << 18) | (uint32_t(p[i + 1] & 0x3F) << 12) |
                     (uint32_t(p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
                len = 4;
            }
            word = wt.test(cp);
        }
        if (word) {
            if (run_cps == 0) run_start = i;
            ++run_cps;
        } else if (run_cps) {
            if (run_cps >= min_cps) out.emplace_back(s + run_start, i - run_start);
            run_cps = 0;
        }
        i += len;
    }
    if (run_cps >= min_cps) out.emplace_back(s + run_start, n - run_start);
}

}  // namespace rowfast
