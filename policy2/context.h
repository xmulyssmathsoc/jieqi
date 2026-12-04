// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "position.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#ifndef POLICY2_TRACE
#include "policy2_weights.h"
#endif

namespace jq::policy2 {
// All inputs are known before the move, including the movement role of a covered piece.
struct Context {
    uint8_t kind, from, to, phase, tactical, distance, approach, balance;
};
static_assert(sizeof(Context) == 8);
constexpr int dims = 6416;

inline Context context(const Position& p, Move move) {
    const int src = from_sq(move), dst = to_sq(move);
    const Color us = p.stm;
    const int enemyKing = p.kingSq[~us];
    const int dark = p.darkCount[us] + p.darkCount[~us];
    const int darkDiff = p.darkCount[us] - p.darkCount[~us];
    const auto distance = [&](int sq) {
        return std::max(std::abs(rank_of(sq)-rank_of(enemyKing)), std::abs(file_of(sq)-file_of(enemyKing)));
    };
    const auto orient = [&](int sq) { return us == RED ? sq : make_sq(file_of(sq), 9-rank_of(sq)); };
    const auto occ = (p.occBB & ~sq_bb(src)) | sq_bb(dst);
    const bool attacked = p.attacked(~us, src);
    const bool exposed = p.attacked_bb(~us, dst, occ, p.byColorBB[~us]);
    const bool defended = p.attacked_bb(us, dst, occ, p.byColorBB[us] & ~sq_bb(src));
    const int threat = int(attacked) + 2*int(exposed) + 4*int(defended) + 8*int(p.gives_check(move));
    return {uint8_t(type_of(p.board[src])-1), uint8_t(orient(src)), uint8_t(orient(dst)),
            uint8_t((dark>0)+(dark>6)+(dark>16)), uint8_t(threat), uint8_t(distance(dst)),
            uint8_t(9+distance(src)-distance(dst)), uint8_t(1+(darkDiff>1)-(darkDiff< -1))};
}

inline std::array<int,12> indices(Context c) {
    const int r0=rank_of(c.from), r1=rank_of(c.to), f0=file_of(c.from), f1=file_of(c.to);
    const int c0=std::min(f0,8-f0), c1=std::min(f1,8-f1);
    const int a=c.kind*50+r0*5+c0, b=c.kind*50+r1*5+c1;
    return {a, 400+b, 800+(c.kind*19+r1-r0+9)*9+std::abs(f1-f0), 2168+c.kind,
            2176+c.kind*9+c1-c0+4, 2248+c.phase*400+a, 3848+c.phase*400+b,
            5448+c.kind*16+c.tactical, 5576+(c.phase*8+c.kind)*16+c.tactical,
            6088+c.kind*10+c.distance, 6168+c.kind*19+c.approach,
            6320+(c.phase*8+c.kind)*3+c.balance};
}
#ifndef POLICY2_TRACE
inline int score(const Position& p, Move m) {
    int sum=0;
    for (const int index : indices(context(p,m))) sum+=learned[index];
    return sum;
}
#endif
}
