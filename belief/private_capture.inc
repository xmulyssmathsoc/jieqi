// SPDX-License-Identifier: GPL-3.0-or-later
// Assign a single opponent reply using public geometry only. Then compare a
// fixed follow-up with the best identity-contingent follow-up for the capturer.
int Worker::capture_information(Move capture) {
    for (const auto& item : captureCache)
        if (item.first == capture) return item.second;
    const int64_t allowance = G.timed ? std::min<int64_t>(4000, G.maximumMs * 100) : 4000;
    if (captureUs >= allowance || captureEvals >= 480) return 0;
    const auto start = Clock::now();
    auto deadline = start + std::chrono::microseconds(allowance - captureUs);
    if (G.timed) deadline = std::min(deadline, G.start + std::chrono::milliseconds(G.maximumMs - 1));
    if (deadline <= start) return 0;
    const Color us = pos.stm, victim = ~us;
    Position line = pos;
    auto reveals = [](const Position& board, Move move) {
        std::vector<std::pair<Move, double>> result;
        if (!board.is_dark_move(move)) {
            result.emplace_back(move, 1.0);
            return result;
        }
        for (int sl = 0; sl < NUM_SLOTS; ++sl)
            if (int n = board.urn[board.stm][sl])
                result.emplace_back(make_move(from_sq(move), to_sq(move), slot_type(sl)),
                                    double(n) / board.urnTotal[board.stm]);
        return result;
    };
    auto public_rank = [](const Position& b, Move m) {
        const int to = to_sq(m);
        const int tgt = type_of(b.board[to]);
        const bool faceDown = b.is_dark_move(m);
        const int victimValue = tgt == DARK ? 340 : PieceValue[tgt];
        const int attackerValue = faceDown ? 340 : PieceValue[type_of(b.board[from_sq(m)])];
        const int progress = b.stm == RED ? rank_of(to) : 9 - rank_of(to);
        return (tgt ? 4 * victimValue - attackerValue / 3 : 0)
               + (!faceDown && b.gives_check(m) ? 240 : 0)
               + (faceDown ? 22 : 0) + 2 * progress - std::abs(file_of(to) - 4);
    };
    auto exhausted = [&] { return captureEvals >= 480 || Clock::now() >= deadline; };
    double informed = 0, blind = 0;
    for (const auto& [firstMove, firstP] : reveals(line, capture)) {
        if (exhausted()) break;
        StateInfo first;
        line.do_move(firstMove, first);
        Move legal[MAX_MOVES];
        const int num = line.gen_legal(legal);
        if (!num) { line.undo_move(firstMove, first); continue; }
        Move reply = legal[0];
        int top = public_rank(line, reply);
        for (int j = 1; j < num; ++j) {
            const int score = public_rank(line, legal[j]);
            if (score > top) { top = score; reply = legal[j]; }
        }
        // If the reply reveals an identity, the new public draw is conditioned
        // first. Exchangeability gives the capture draw the remaining weights.
        for (const auto& [replyMove, replyP] : reveals(line, reply)) {
            if (exhausted()) break;
            StateInfo second;
            line.do_move(replyMove, second);
            Move actions[MAX_MOVES];
            int n = line.gen_legal(actions);
            int eligible = 0, identities = 0;
            for (int j = 0; j < n; ++j)
                if (!line.is_dark_move(actions[j])) actions[eligible++] = actions[j];
            for (int sl = 0; sl < NUM_SLOTS; ++sl) identities += line.urn[victim][sl] > 0;
            if (eligible >= 2 && identities >= 2 && line.darkCount[victim] > 0) {
                // Fixed shortlist and opponent reply are independent of the
                // private capture. Distinct information sets separate only at
                // our subsequent choice, when we are entitled to use it.
                n = std::min(eligible, 6);
                std::pair<Value, Move> ranking[MAX_MOVES];
                int ranked = 0;
                for (int j = 0; j < eligible && !exhausted(); ++j) {
                    StateInfo preview;
                    line.do_move(actions[j], preview);
                    ranking[ranked++] = {-evaluate(line), actions[j]};
                    line.undo_move(actions[j], preview);
                    ++captureEvals;
                    bump();
                }
                n = std::min(n, ranked);
                std::partial_sort(ranking, ranking + n, ranking + ranked,
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int j = 0; j < n; ++j) actions[j] = ranking[j].second;
                double bestZ[NUM_SLOTS] = {}, bestBlind = 0;
                const int total = line.urnTotal[victim];
                int done = 0;
                for (int j = 0; j < n && !exhausted(); ++j) {
                    StateInfo follow;
                    line.do_move(actions[j], follow);
                    double mean = 0;
                    for (int sl = 0; sl < NUM_SLOTS; ++sl) {
                        const int count = line.urn[victim][sl];
                        if (!count) continue;
                        --line.urn[victim][sl];
                        --line.urnTotal[victim];
                        // Static NNUE uses the observation. No opponent action is
                        // selected while these private identity counts are set.
                        const double q = v2e(-evaluate(line));
                        ++line.urn[victim][sl];
                        ++line.urnTotal[victim];
                        ++captureEvals;
                        bump();
                        mean += double(count) / total * q;
                        bestZ[sl] = std::max(bestZ[sl], q);
                    }
                    line.undo_move(actions[j], follow);
                    ++done;
                    bestBlind = std::max(bestBlind, mean);
                }
                if (done >= 2) {
                    double bestInformed = 0;
                    for (int sl = 0; sl < NUM_SLOTS; ++sl)
                        bestInformed += double(line.urn[victim][sl]) / total * bestZ[sl];
                    // Each branch without a completed comparison contributes zero
                    // gap. Preserve its probability when converting back to cp.
                    const double mass = firstP * replyP;
                    informed += mass * (bestInformed - 0.5);
                    blind += mass * (bestBlind - 0.5);
                }
            }
            line.undo_move(replyMove, second);
        }
        line.undo_move(firstMove, first);
    }
    const int cp = std::max(0, int(e2v_r(std::clamp(0.5 + informed, eMin, eMax)))
                              - int(e2v_r(std::clamp(0.5 + blind, eMin, eMax))));
    captureMax = std::max(captureMax, cp);
    captureCache.emplace_back(capture, cp);
    captureUs += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    return cp;
}

Value Worker::child(Move m, Value alpha, Value beta, int depth, int ply, bool pvNode, bool cutNode, int qply) {
    if (ply != 0 || qply >= 0 || type_of(pos.board[to_sq(m)]) != DARK ||
        pos.darkCount[~pos.stm] <= 1 || !useNN || (alpha <= -VALUE_KNOWN_WIN && beta <= -VALUE_KNOWN_WIN))
        return child_raw(m, alpha, beta, depth, ply, pvNode, cutNode, qply);
    const int bonus = capture_information(base_move(m));
    const Value lo = std::abs(alpha) < VALUE_KNOWN_WIN ? Value(alpha - bonus) : alpha;
    const Value hi = std::abs(beta) < VALUE_KNOWN_WIN ? Value(beta - bonus) : beta;
    if (lo >= hi) return child_raw(m, alpha, beta, depth, ply, pvNode, cutNode, qply);
    const Value v = child_raw(m, lo, hi, depth, ply, pvNode, cutNode, qply);
    return std::abs(v) < VALUE_KNOWN_WIN ? std::min(Value(VALUE_KNOWN_WIN - 1), Value(v + bonus)) : v;
}
