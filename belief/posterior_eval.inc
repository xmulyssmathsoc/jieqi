// SPDX-License-Identifier: GPL-3.0-or-later
const int16_t* view[2] = {acc.v[0], acc.v[1]};
int squareScore[2] = {acc.ps[0][b], acc.ps[1][b]};
int boardMaterial = m.material;
alignas(64) int16_t correctedView[2][MAX_W];
for (int color = 0; color < 2; ++color) {
    if (!m.unknownDeaths[color]) continue;
    const auto& delta = posterior_offset(m.urnCode[color], m.unknownDeaths[color]);
    boardMaterial -= delta.material;
    for (int perspective = 0; perspective < 2; ++perspective) {
        const int relative = color ^ perspective;
        squareScore[perspective] += delta.square[relative][b];
        for (int h = 0; h < g_W; ++h)
            correctedView[perspective][h] = int16_t(int(view[perspective][h]) + delta.features[relative][h]);
        view[perspective] = correctedView[perspective];
    }
}
