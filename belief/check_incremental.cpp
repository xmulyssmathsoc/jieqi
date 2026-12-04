// SPDX-License-Identifier: GPL-3.0-or-later
#include "hnnue.h"
#include <iostream>
#include <random>
#include <string>

int main(int argc, char** argv) {
    using namespace jq;
    std::string error;
    if (argc != 2 || !hnn::load(argv[1], &error)) return 1;
    std::mt19937 rng(81723);
    int checked = 0, uncertain = 0;
    for (int game = 0; game < 30; ++game) {
        Position p;
        if (!p.set_fen(START_FEN, &error)) return 2;
        hnn::Acc acc, next, full;
        hnn::refresh_nocache(p, acc);
        for (int ply = 0; ply < 160; ++ply) {
            Move legal[MAX_MOVES];
            const int n = p.gen_legal(legal);
            if (!n) break;
            Move move = legal[rng() % n];
            if (p.is_dark_move(move)) {
                int draw = rng() % p.urnTotal[p.stm], i = 0;
                while (draw >= p.urn[p.stm][i]) draw -= p.urn[p.stm][i++];
                move = make_move(from_sq(move), to_sq(move), slot_type(i));
            }
            StateInfo state;
            hnn::Delta delta;
            hnn::make_delta(p, move, delta);
            p.do_move(move, state);
            hnn::update(acc, next, delta);
            hnn::refresh_nocache(p, full);
            for (int c = 0; c < 2; ++c)
                if (next.m.unknownDeaths[c] != full.m.unknownDeaths[c] ||
                    next.m.urnCode[c] != full.m.urnCode[c] ||
                    hnn::evaluate(next, Color(c)) != hnn::evaluate(full, Color(c))) {
                    std::cerr << "mismatch at " << p.fen() << "\n";
                    return 3;
                }
            uncertain += bool(next.m.unknownDeaths[0] || next.m.unknownDeaths[1]);
            ++checked;
            acc = next;
        }
    }
    std::cout << "Incremental vs full evaluation matched in both perspectives at "
              << checked << " positions, " << uncertain << " with missing identities.\n";
    return uncertain == 0;
}
