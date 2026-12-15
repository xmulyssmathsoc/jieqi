// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "quiet_policy.h"

namespace jq::policy {
static_assert(std::size(weights) == 5448);
inline int phase_score(Color side, PieceType type, int src, int dst, int dark) {
    const int location = score(side, type, src, dst);
    const int phase = (dark > 0) + (dark > 6) + (dark > 16);
    const int row = phase * 400 + (int(type) - 1) * 50;
    auto cell = [side](int square) {
        const int rank = side == RED ? rank_of(square) : 9 - rank_of(square);
        const int file = file_of(square);
        return 5 * rank + std::min(file, 8 - file);
    };
    return location + weights[2248 + row + cell(src)] + weights[3848 + row + cell(dst)];
}
}
