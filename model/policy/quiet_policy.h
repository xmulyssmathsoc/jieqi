// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "types.h"
#include "policy_weights.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace jq::policy {
using Table = std::array<std::array<std::array<int16_t, 90>, 90>, 8>;

inline const Table& priors() {
    static const Table table = [] {
        Table values{};
        for (int kind = 0; kind < 8; ++kind) {
            for (int src = 0; src < 90; ++src) {
                for (int dst = 0; dst < 90; ++dst) {
                    const int r0 = rank_of(src), r1 = rank_of(dst);
                    const int f0 = file_of(src), f1 = file_of(dst);
                    const int col0 = std::min(f0, 8 - f0), col1 = std::min(f1, 8 - f1);
                    const int w = weights[kind * 50 + 5 * r0 + col0]
                                + weights[400 + kind * 50 + 5 * r1 + col1]
                                + weights[800 + (19 * kind + r1 - r0 + 9) * 9 + std::abs(f1-f0)]
                                + weights[2168 + kind]
                                + weights[2176 + 9 * kind + col1 - col0 + 4];
                    values[kind][src][dst] = static_cast<int16_t>(w);
                }
            }
        }
        return values;
    }();
    return table;
}

inline int score(Color side, PieceType kind, int from, int to) {
    if (side == BLACK) {
        from = (9-rank_of(from))*9 + file_of(from);
        to = (9-rank_of(to))*9 + file_of(to);
    }
    return priors()[int(kind) - 1][from][to];
}
} // namespace jq::policy
