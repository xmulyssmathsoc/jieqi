// SPDX-License-Identifier: GPL-3.0-or-later
#include "context.h"
#include "tables.h"
#include "bitboard.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
int square(char file, char rank) { return (rank-'0')*9+file-'a'; }
jq::Move decode(const std::string& text) {
    return jq::make_move(square(text[0],text[1]), square(text[2],text[3]));
}
}

int main() {
    std::ios::sync_with_stdio(false);
    jq::init_tables();
    jq::Position pos;
    std::string line, fen, legal, err;
    while (std::getline(std::cin, line)) {
        if (!std::getline(std::cin, fen) || !std::getline(std::cin, legal) || !pos.set_fen(fen,&err)) {
            std::cerr << "Invalid public observer FEN: " << err << '\n'; return 2;
        }
        int group, fold, weight, variant;
        std::string label, token;
        std::istringstream header(line), referee(legal);
        header >> group >> fold >> weight >> variant >> label;
        if (!header || label.size()!=4) return 3;
        std::vector<jq::Move> moves;
        while (referee>>token) {
            if (token.size()!=4) return 4;
            moves.push_back(decode(token));
        }
        std::sort(moves.begin(),moves.end());
        jq::Move other[jq::MAX_MOVES];
        int count=pos.gen_legal(other);
        const auto end=std::remove_if(other,other+count,[&](auto m){return pos.is_capture(m);});
        std::sort(other,end);
        if (size_t(end-other)!=moves.size() || !std::equal(moves.begin(),moves.end(),other)) {
            std::cerr << "Independent legal quiet lists differ: " << fen << '\n'; return 5;
        }
        auto action=std::find(moves.begin(),moves.end(),decode(label));
        if (action==moves.end() || moves.size()<2 || moves.size()>=255) return 6;
        const uint16_t record[4]={uint16_t(group),uint16_t(fold | (weight<<2) | (variant<<10)),uint16_t(moves.size()),uint16_t(action-moves.begin())};
        std::cout.write(reinterpret_cast<const char*>(record),sizeof record);
        for (auto m : moves) {
            auto c=jq::policy2::context(pos,m);
            std::cout.write(reinterpret_cast<const char*>(&c),sizeof c);
        }
    }
    return std::cout ? 0 : 7;
}
