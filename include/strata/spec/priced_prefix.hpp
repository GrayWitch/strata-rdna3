#pragma once
#include "strata/spec/draft_policy.hpp"
#include <cmath>

namespace strata::spec {

// DFlash2 proposes the block in one call. Keep the existing confidence ceiling;
// shorten verification only when the estimated committed tokens/ms buy >=3%.
inline int priced_prefix(const DraftPolicy& policy, const float* probs, int rows) {
    if (!probs || rows <= 1 || rows > DraftPolicy::kMaxT) return rows;
    double expected = 1.0, reach = 1.0, best = 0.0;
    int width = rows;
    for (int k = 1; k <= rows; ++k) {
        const double cost = policy.cost_ms(k);
        if (!std::isfinite(cost) || cost <= 0.0) return rows;
        const double rate = expected / cost;
        if (k == rows) return best >= rate * 1.03 ? width : rows;
        if (rate > best) { best = rate; width = k; }
        const float p = probs[k - 1];
        if (!std::isfinite(p) || p < 0.0f || p > 1.0f) return rows;
        reach *= policy.draft_rate(p);
        expected += reach;
    }
    return rows;
}

}  // namespace strata::spec
