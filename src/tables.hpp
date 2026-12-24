// Lookup from a raw category value to a precomputed code.
//
// A category is a string, a number, None or NaN. The table is built once, when
// a pipeline is compiled, and already includes the encoder's options (dropped
// and infrequent categories, handling of unknown and missing values), so
// encoding a value at prediction time is a single probe.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "vocab.hpp"

namespace rowfast {

constexpr int32_t kNoOutput = -1;     // the value contributes nothing
constexpr int32_t kUnknownError = -2; // the encoder rejects the value

// A number as a hashable key: integral values compare equal whether they
// arrive as int or float, and int64 values keep all their digits.
struct NumKey {
    uint64_t bits;
    bool integral;
    bool operator==(const NumKey &o) const { return bits == o.bits && integral == o.integral; }
};

inline NumKey key_of(int64_t v) { return {static_cast<uint64_t>(v), true}; }

inline NumKey key_of(double v) {
    if (v >= -9223372036854775808.0 && v < 9223372036854775808.0) {
        const int64_t i = static_cast<int64_t>(v);
        if (static_cast<double>(i) == v) return key_of(i);
    }
    NumKey k{0, false};
    std::memcpy(&k.bits, &v, sizeof v);
    return k;
}

class NumTable {
public:
    void insert(NumKey k, int32_t code) {
        if ((n_ + 1) * 2 > slots_.size()) grow();
        Slot &s = slots_[probe(k)];
        if (!s.used) ++n_;
        s = {k, code, true};
    }

    // Returns true and sets code if k is present.
    bool find(NumKey k, int32_t &code) const {
        if (n_ == 0) return false;
        const Slot &s = slots_[probe(k)];
        if (!s.used) return false;
        code = s.code;
        return true;
    }

private:
    struct Slot {
        NumKey key{0, false};
        int32_t code = 0;
        bool used = false;
    };

    size_t probe(NumKey k) const {
        const size_t mask = slots_.size() - 1;
        size_t i = mix64(k.bits ^ (k.integral ? 0x9e3779b97f4a7c15ULL : 0)) & mask;
        while (slots_[i].used && !(slots_[i].key == k)) i = (i + 1) & mask;
        return i;
    }

    void grow() {
        std::vector<Slot> old;
        old.swap(slots_);
        slots_.assign(old.empty() ? 16 : old.size() * 2, Slot{});
        for (const Slot &s : old)
            if (s.used) slots_[probe(s.key)] = s;
    }

    std::vector<Slot> slots_;
    size_t n_ = 0;
};

struct CategoryTable {
    StringTable strings;
    std::vector<int32_t> string_codes;  // by StringTable id
    NumTable numbers;
    int32_t none_code = kNoOutput;      // None in a data frame or array
    int32_t row_none_code = kNoOutput;  // None in a row passed on its own
    int32_t nan_code = kNoOutput;
    int32_t unknown_code = kNoOutput;

    int32_t of(std::string_view s) const {
        const int32_t id = strings.find(s);
        return id < 0 ? unknown_code : string_codes[id];
    }
    int32_t of(NumKey k) const {
        int32_t code;
        return numbers.find(k, code) ? code : unknown_code;
    }
    int32_t of(double v) const { return std::isnan(v) ? nan_code : of(key_of(v)); }
};

}  // namespace rowfast
