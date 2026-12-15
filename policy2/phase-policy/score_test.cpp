// SPDX-License-Identifier: GPL-3.0-or-later
// Compile with the released runtime and the feature extractor's context.h.
#include "phase_policy.h"
#include "context.h"
#include <cstdio>

int main() {
    long count = 0;
    for (int side = 0; side < 2; ++side)
        for (int kind = 0; kind < 8; ++kind)
            for (int src = 0; src < 90; ++src)
                for (int dst = 0; dst < 90; ++dst)
                    for (int dark : {0, 1, 6, 7, 16, 17, 30}) {
                        auto orient = [side](int sq) {
                            return static_cast<uint8_t>(side == jq::RED ? sq : jq::make_sq(jq::file_of(sq), 9-jq::rank_of(sq)));
                        };
                        jq::policy2::Context c{};
                        c.kind = kind;
                        c.from = orient(src);
                        c.to = orient(dst);
                        c.phase = (dark > 0) + (dark > 6) + (dark > 16);
                        int expected = 0;
                        for (int idx : jq::policy2::indices(c))
                            if (idx < 5448)
                                expected += jq::policy::weights[idx];
                        int actual = jq::policy::phase_score(jq::Color(side), jq::PieceType(kind+1), src, dst, dark);
                        if (actual != expected)
                            return 1;
                        ++count;
                    }
    std::printf("%ld phase scores matched the training expression\n", count);
}
