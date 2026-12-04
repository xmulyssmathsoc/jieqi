// SPDX-License-Identifier: GPL-3.0-or-later
// Select the one exact reveal that maximally reduces variance in the weighted
// full-urn deep score. mu and covariance are learned on disjoint game layouts.
if (mixCall && (ply == 0 || (pvNode && ply <= 2)) && depth >= 5 && n > 1 && top == 1 && !skipRep) {
    static constexpr double mu[NUM_SLOTS] = @MEAN@;
    static constexpr double cov[NUM_SLOTS][NUM_SLOTS] = @COVARIANCE@;
    double scale[NUM_SLOTS], prob[NUM_SLOTS], center = 0;
    for (int i = 0; i < n; ++i) {
        prob[i] = double(cnt[i]) / p.urnTotal[us];
        scale[i] = std::max(.08, 4.0 * e0[i] * (1.0 - e0[i]));
        center += prob[i] * (e0[i] + mu[slots[i]] * scale[i]);
    }
    double bestGain = -1;
    for (int j = 0; j < n; ++j) {
        double cross = 0;
        for (int i = 0; i < n; ++i)
            cross += prob[i] * scale[i] * scale[j] * cov[slots[i]][slots[j]];
        const double var = scale[j] * scale[j] * cov[slots[j]][slots[j]];
        const double w = std::clamp(cross / var, .08, 1.5);
        const double gain = 2 * w * cross - w * w * var;
        if (gain > bestGain) {
            bestGain = gain;
            cvI = j;
            stratWeight = w;
        }
    }
    stratOffset = center - stratWeight * (e0[cvI] + mu[slots[cvI]] * scale[cvI]);
}
