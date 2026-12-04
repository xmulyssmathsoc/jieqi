// SPDX-License-Identifier: GPL-3.0-or-later
// E[embedding of the live urn] minus the ordinary unseen-pool embedding.
// Each threshold feature of the identity counts is a hypergeometric tail.
constexpr int UrnRadix[NUM_SLOTS] = {1, 3, 9, 27, 81, 243};

struct alignas(64) PosteriorOffset {
    int16_t features[2][MAX_W]{};
    int32_t square[2][NPSQT]{};
    int material = 0;
    int key = -1;
    unsigned generation = 0;
};

int combinations(int n, int k) {
    if (k < 0 || k > n) return 0;
    int result = 1;
    for (int i = 1; i <= std::min(k, n - k); ++i)
        result = result * (n - i + 1) / i;
    return result;
}

const PosteriorOffset& posterior_offset(int code, int missing) {
    static thread_local PosteriorOffset cache[256];
    const int key = code * 16 + missing;
    const unsigned gen = g_gen.load(std::memory_order_relaxed);
    auto& result = cache[(unsigned(key) * 2654435761u) >> 24];
    if (result.key == key && result.generation == gen) return result;
    int count[NUM_SLOTS], unseen = 0, material = 0;
    for (int i = 0; i < NUM_SLOTS; ++i) {
        count[i] = code / UrnRadix[i] % (i == NUM_SLOTS - 1 ? 6 : 3);
        unseen += count[i];
        material += count[i] * PIECE_VAL[i];
    }
    const int denominator = combinations(unseen, missing);
    const double inverse = 1.0 / denominator;
    result.material = int(std::lround(double(material) * missing / unseen));
    for (int relative = 0; relative < 2; ++relative) {
        alignas(64) int64_t featureSum[MAX_W]{};
        int64_t squareSum[NPSQT]{};
        for (int i = 0; i < NUM_SLOTS; ++i) {
            int fallingShort = 0;
            for (int j = 1; j <= count[i]; ++j) {
                const int removed = count[i] - j + 1;
                fallingShort += combinations(count[i], removed) * combinations(unseen - count[i], missing - removed);
                if (!fallingShort) continue;
                const int f = urn_feat(RED, Color(relative), i, j);
                const auto* row = g_ftW.get() + size_t(f) * g_W;
                const auto* ps = g_psqt.get() + size_t(f) * NPSQT;
                for (int h = 0; h < g_W; ++h) featureSum[h] -= int64_t(fallingShort) * row[h];
                for (int b = 0; b < NPSQT; ++b) squareSum[b] -= int64_t(fallingShort) * ps[b];
            }
        }
        for (int h = 0; h < g_W; ++h)
            result.features[relative][h] = int16_t(std::lround(featureSum[h] * inverse));
        for (int b = 0; b < NPSQT; ++b)
            result.square[relative][b] = int32_t(std::lround(squareSum[b] * inverse));
    }
    result.generation = gen;
    result.key = key;
    return result;
}
