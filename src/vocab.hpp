// Open-addressing string -> id table used for the vocabulary and stop words.
//
// Terms are stored once in a byte arena and referenced by offset, so growing
// the arena never invalidates the table. Ids are dense, assigned in insertion
// order, which matches scikit-learn's defaultdict(len) vocabulary.
#pragma once

#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace rowfast {

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32;
    return x;
}

inline uint64_t load8(const char *p) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    return w;
}

inline uint64_t load4(const char *p) {
    uint32_t w;
    std::memcpy(&w, p, 4);
    return w;
}

// Word-at-a-time hash with fixed-size loads only (no variable-length memcpy),
// in the style of wyhash's short-input path. Strong enough for a
// power-of-two linear-probe table.
inline uint64_t hash_bytes(const char *p, size_t n) {
    const unsigned char *u = reinterpret_cast<const unsigned char *>(p);
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t(n) * 0xff51afd7ed558ccdULL);
    uint64_t w;
    if (n >= 8) {
        size_t i = 0;
        for (; i + 8 < n; i += 8) h = (h ^ mix64(load8(p + i))) * 0x9e3779b97f4a7c15ULL;
        w = load8(p + n - 8);  // overlapping tail
    } else if (n >= 4) {
        w = (load4(p) << 32) | load4(p + n - 4);
    } else if (n > 0) {
        w = (uint64_t(u[0]) << 16) | (uint64_t(u[n >> 1]) << 8) | u[n - 1];
    } else {
        w = 0;
    }
    h ^= w;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 31;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 29;
    return h;
}

class StringTable {
public:
    StringTable() { rehash(16); }

    size_t size() const { return off_.size(); }

    std::string_view term(int32_t id) const {
        return {arena_.data() + off_[id], len_[id]};
    }

    // Returns the id of s, or -1.
    int32_t find(std::string_view s) const { return find(s, hash_bytes(s.data(), s.size())); }

    // Same, with h == hash_bytes(s).
    int32_t find(std::string_view s, uint64_t h) const {
        size_t i = h & mask_;
        for (;;) {
            const Slot &sl = slots_[i];
            if (sl.id < 0) return -1;
            if (sl.hash == h && sl.len == s.size() && equal(sl, s)) return sl.id;
            i = (i + 1) & mask_;
        }
    }

    // Returns the id of s, inserting it with the next dense id if absent.
    int32_t get_or_insert(std::string_view s) {
        return get_or_insert(s, hash_bytes(s.data(), s.size()));
    }

    // Same, with h == hash_bytes(s).
    int32_t get_or_insert(std::string_view s, uint64_t h) {
        size_t i = h & mask_;
        for (;;) {
            const Slot &sl = slots_[i];
            if (sl.id < 0) break;
            if (sl.hash == h && sl.len == s.size() && equal(sl, s)) return sl.id;
            i = (i + 1) & mask_;
        }
        const int32_t id = static_cast<int32_t>(off_.size());
        Slot &sl = slots_[i];
        sl.hash = h;
        sl.off = arena_.size();
        sl.id = id;
        sl.len = static_cast<uint32_t>(s.size());
        off_.push_back(sl.off);
        len_.push_back(sl.len);
        arena_.insert(arena_.end(), s.begin(), s.end());
        if (off_.size() * 2 > slots_.size()) rehash(slots_.size() * 2);
        return id;
    }

private:
    // Everything a probe needs sits in the slot, so a hit costs one cache
    // line for the slot and one for the term bytes.
    struct Slot {
        uint64_t hash = 0;
        uint64_t off = 0;
        int32_t id = -1;
        uint32_t len = 0;
    };

    bool equal(const Slot &sl, std::string_view s) const {
        return std::memcmp(arena_.data() + sl.off, s.data(), s.size()) == 0;
    }

    void rehash(size_t n) {
        std::vector<Slot> old;
        old.swap(slots_);
        slots_.assign(n, Slot{});
        mask_ = n - 1;
        for (const Slot &sl : old) {
            if (sl.id < 0) continue;
            size_t i = sl.hash & mask_;
            while (slots_[i].id >= 0) i = (i + 1) & mask_;
            slots_[i] = sl;
        }
    }

    std::vector<char> arena_;
    std::vector<uint64_t> off_;
    std::vector<uint32_t> len_;
    std::vector<Slot> slots_;
    size_t mask_ = 0;
};

}  // namespace rowfast
