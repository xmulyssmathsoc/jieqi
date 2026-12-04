// SPDX-License-Identifier: GPL-3.0-or-later
// At the root use two strata of reveal outcomes. Choose a split that minimizes
// posterior within-group variance of the shallow expected score. Refine one
// representative in each group and use the shallow score as a control variate.
if (mixCall && ply == 0 && depth >= 2 && n > 1) {
    int order[NUM_SLOTS];
    double totalScore = 0;
    for (int i = 0; i < n; ++i) {
        order[i] = i;
        totalScore += cnt[i] * e0[i];
    }
    std::stable_sort(order, order + n, [&](int i, int j) { return e0[i] < e0[j]; });
    const int total = p.urnTotal[us];
    double bestVariance = -1, leftScore = 0;
    int split = 1, leftCount = 0;
    for (int j = 1; j < n; ++j) {
        const int i = order[j - 1];
        leftCount += cnt[i];
        leftScore += cnt[i] * e0[i];
        const int rightCount = total - leftCount;
        const double gap = leftScore / leftCount - (totalScore - leftScore) / rightCount;
        const double explained = leftCount * rightCount * gap * gap;
        if (explained > bestVariance) {
            bestVariance = explained;
            split = j;
        }
    }
    int count[2] = {}, anchor[2] = {};
    double sum[2] = {}, distance[2] = {1e6, 1e6};
    for (int j = 0; j < n; ++j) {
        const int g = j >= split, i = order[j];
        count[g] += cnt[i];
        sum[g] += cnt[i] * e0[i];
    }
    for (int j = 0; j < n; ++j) {
        const int g = j >= split, i = order[j];
        const double error = std::abs(e0[i] - sum[g] / count[g]);
        if (error < distance[g] || (error == distance[g] && cnt[i] > cnt[anchor[g]])) {
            distance[g] = error;
            anchor[g] = i;
        }
    }
    const int mainGroup = count[0] >= count[1] ? 0 : 1;
    const int aux = anchor[1 - mainGroup];
    const Value auxScore = subPv(make_move(from, to, slot_type(slots[aux])), depth - 1);
    if (G.stop) return VALUE_ZERO;
    cvI = anchor[mainGroup];
    const double primaryMass = double(count[mainGroup]) / total;
    stratWeight = primaryMass;
    stratOffset = totalScore / total + (1 - primaryMass) * (v2e(auxScore) - e0[aux])
                  - primaryMass * e0[cvI];
}
