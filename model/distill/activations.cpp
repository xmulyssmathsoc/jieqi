// SPDX-License-Identifier: GPL-3.0-or-later
#include "bitboard.h"
#include "nnue.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>

// One FEN per input line; fixed little-endian uint32 metadata followed by the
// exact two product-transformer activations in scalar NNUE storage order.
int main(int argc, char** argv) {
    if (argc != 2 && (argc != 3 || std::string(argv[2]) != "--ft")) return 2;
    std::ios::sync_with_stdio(false);
    jq::BB::init();
    std::string error, fen;
    if (!jq::nnue::load(argv[1], &error)) { std::cerr << error << '\n'; return 1; }
    const int width = jq::hnn::width();
    jq::Position pos;
    alignas(64) jq::nnue::Accumulator acc;
    while (std::getline(std::cin, fen)) {
        if (!pos.set_fen(fen, &error)) { std::cerr << fen << ": " << error << '\n'; return 1; }
        jq::nnue::refresh(pos, acc);
        const auto& h = acc.hnn;
        if (argc == 3) {
            // Piece-square feature rows and the teacher's 128 threat-bearing
            // preactivations, first from Red's perspective, then from Black's.
            for (const auto side : {jq::RED, jq::BLACK}) {
                int16_t rows[32];
                std::fill(std::begin(rows), std::end(rows), -1);
                int n = 0;
                for (int s = 0; s < 90; ++s) {
                    const auto piece = pos.board[s];
                    if (!piece) continue;
                    const int r = side == jq::RED ? jq::rank_of(s) : 9-jq::rank_of(s);
                    const int f = h.m.mirror[side] ? 8-jq::file_of(s) : jq::file_of(s);
                    const int plane = int(jq::type_of(piece)) - 1 + 8*(jq::color_of(piece)!=side);
                    rows[n++] = int16_t(int(h.m.kb[side])*1440 + plane*90 + 9*r + f);
                }
                std::cout.write(reinterpret_cast<const char*>(rows), sizeof(rows));
                std::cout.write(reinterpret_cast<const char*>(h.v[side]), 128*sizeof(int16_t));
            }
            continue;
        }
        const int bucket = std::min((h.m.pieces - 1)/4, 7) + 8*(h.m.dark > 0);
        int psqt, positional;
        const int value = jq::hnn::runtime_value(h, pos.stm, &psqt, &positional);
        int32_t meta[] = {bucket, value, psqt, positional, h.m.material, h.m.noCapture};
        std::cout.write(reinterpret_cast<const char*>(meta), sizeof(meta));
        for (const auto side : {pos.stm, ~pos.stm}) {
            unsigned char x[jq::hnn::MAX_W/2];
            for (int i = 0; i < width / 2; ++i) {
                const auto a = std::clamp<int>(h.v[side][i], 0, 127);
                const auto b = std::clamp<int>(h.v[side][i+width/2], 0, 127);
                x[i] = static_cast<unsigned char>((a*b) >> 7);
            }
            std::cout.write(reinterpret_cast<const char*>(x), width/2);
        }
    }
    if (!std::cout) return 1;
}
