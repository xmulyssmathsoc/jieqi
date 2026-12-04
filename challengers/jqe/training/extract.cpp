// SPDX-License-Identifier: MIT
#include "nnue.h"
#include "tables.h"
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <string>

namespace {
float sample[18];
}
extern "C" void save_jqe_hidden(const float* h1, float psqt) {
    std::memcpy(sample, h1, 16 * sizeof(float));
    sample[16] = psqt;
}
int main(int argc, char** argv) {
    const bool inputs = argc == 3 && std::string(argv[2]) == "--inputs";
    if (argc != 2 && !inputs) return 2;
    std::ios::sync_with_stdio(false);
    jq::init_tables();
    jq::nnue::set_flush_denormals();
    std::string fen, err;
    if (!jq::nnue::load(argv[1], &err) || !jq::nnue::quantized()) {
        std::cerr << err << '\n';
        return 1;
    }
    jq::Position pos;
    jq::nnue::Accumulator acc;
    while (std::getline(std::cin, fen)) {
        if (!pos.set_fen(fen, &err)) { std::cerr << err << ' ' << fen << '\n'; return 1; }
        jq::nnue::refresh(pos, acc);
        if (inputs) {
            uint8_t bytes[512];
            int i = 0;
            for (const auto side : {pos.stm, ~pos.stm})
                for (int k = 0; k < 256; ++k)
                    bytes[i++] = uint8_t((std::clamp<int>(acc.q[side][k], 0, 254) + 1) >> 1);
            std::cout.write(reinterpret_cast<const char*>(bytes), sizeof bytes);
            continue;
        }
        sample[17] = float(jq::nnue::evaluate(acc, pos.stm));
        std::cout.write(reinterpret_cast<const char*>(sample), sizeof sample);
    }
    return std::cout ? 0 : 1;
}
