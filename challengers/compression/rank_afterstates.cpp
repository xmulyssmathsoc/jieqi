// SPDX-License-Identifier: GPL-3.0-or-later
#include "bitboard.h"
#include "nnue.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ios::sync_with_stdio(false);
    jq::BB::init();
    std::string error, row;
    if (!jq::nnue::load(argv[1], &error) || jq::hnn::width() != 768) {
        std::cerr << error << '\n';
        return 1;
    }
    jq::Position p;
    jq::hnn::Acc acc;
    while (std::getline(std::cin, row)) {
        const auto first = row.find('\t'), second = row.find('\t', first + 1);
        if (first == row.npos || second == row.npos) return 2;
        const int id = std::stoi(row.substr(0, first));
        const auto chosen = jq::parse_move_coords(row.substr(first + 1, second - first - 1));
        if (!p.set_fen(row.substr(second + 1), &error)) { std::cerr << error << '\n'; return 2; }
        if (!chosen || p.board[jq::to_sq(chosen)] || p.is_dark_move(chosen)) continue;
        jq::Move moves[jq::MAX_MOVES];
        const int count = p.gen_legal(moves);
        int candidates = 0;
        bool found = false;
        for (int j = 0; j < count; ++j) {
            const auto m = moves[j];
            if (p.board[jq::to_sq(m)] || p.is_dark_move(m)) continue;
            moves[candidates++] = m;
            found |= m == chosen;
        }
        if (!found || candidates < 2) continue;
        for (int j = 0; j < candidates; ++j) {
            jq::StateInfo s;
            const auto m = moves[j];
            p.do_move(m, s);
            jq::hnn::refresh(p, acc);
            const auto& a = acc.m;
            const int bucket = std::min((a.pieces - 1) / 4, 7) + 8 * (a.dark > 0);
            const int32_t fields[] = {id, int(m == chosen), bucket, jq::hnn::runtime_value(acc, p.stm),
                                      a.material, a.noCapture, int(p.checkHist.back() != 0), int(m)};
            std::cout.write(reinterpret_cast<const char*>(fields), sizeof fields);
            for (const auto side : {p.stm, ~p.stm}) {
                uint8_t x[384];
                for (int k = 0; k < 384; ++k)
                    x[k] = uint8_t((std::clamp<int>(acc.v[side][k],0,127) *
                                    std::clamp<int>(acc.v[side][k+384],0,127)) >> 7);
                std::cout.write(reinterpret_cast<const char*>(x), sizeof x);
            }
            p.undo_move(m, s);
        }
    }
    return std::cout ? 0 : 1;
}
