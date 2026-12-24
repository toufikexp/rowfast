// Decision-tree ensembles.
//
// Nodes of all trees sit in one array, each tree in preorder, so the left
// child is always the next node and only the right child is stored.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace rowfast {

struct TreeNode {
    double threshold = 0;
    int32_t feature = 0;  // < 0: a leaf whose value index is ~feature
    uint32_t right = 0;   // index of the right child; top bit: NaN goes left
};

constexpr uint32_t kNanLeft = 0x80000000u;

struct Forest {
    std::vector<TreeNode> nodes;
    std::vector<uint32_t> roots;
    std::vector<double> values;  // width values per leaf
    int32_t width = 1;           // outputs held by one leaf
    double scale = 0;            // if not 0, values are added as fma(scale, value, sum)

    template <bool HasNan>
    int32_t leaf(uint32_t i, const double *x) const {
        const TreeNode *base = nodes.data();
        for (;;) {
            const TreeNode &t = base[i];
            if (t.feature < 0) return ~t.feature;
            const double v = x[t.feature];
            bool left = v <= t.threshold;
            if (HasNan && v != v) left = (t.right & kNanLeft) != 0;
            i = left ? i + 1 : (t.right & ~kNanLeft);
        }
    }

    // out[0..n_out): tree t adds its leaf to out[t % n_out] when leaves hold
    // one value, or to the whole of out when they hold n_out. Trees are added
    // in order, so rounding matches scikit-learn's running sum.
    template <bool HasNan>
    void add(const double *x, double *out, int32_t n_out) const {
        const size_t n = roots.size();
        if (width == 1) {
            int32_t k = 0;
            for (size_t t = 0; t < n; ++t) {
                const double v = values[leaf<HasNan>(roots[t], x)];
                out[k] = scale != 0 ? std::fma(scale, v, out[k]) : out[k] + v;
                if (++k == n_out) k = 0;
            }
            return;
        }
        for (size_t t = 0; t < n; ++t) {
            const double *v = values.data() + size_t(leaf<HasNan>(roots[t], x)) * width;
            for (int32_t k = 0; k < width; ++k) out[k] += v[k];
        }
    }
};

}  // namespace rowfast
