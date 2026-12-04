"""Build the hypergeometric live-urn feature correction on pinned AB-JChess."""
from pathlib import Path
import sys

origin = Path(__file__).resolve().parent
src = Path(sys.argv[1]) / "abjchess/src"
hpp = src / 'hnnue.h'
h = hpp.read_text().replace('struct Meta {', 'struct Meta {\n    int16_t urnCode[2]{};\n    int8_t unknownDeaths[2]{};')
hpp.write_text(h)
cpp = src / 'hnnue.cpp'
s = cpp.read_text()
def before(needle, addition):
    global s
    if s.count(needle) != 1:
        raise RuntimeError(f"unexpected number of anchors: {needle}")
    s = s.replace(needle, addition + '\n' + needle)
before('int features(const Position&', (origin/'posterior.inc').read_text())
before('    m.material = int16_t(material);', '''    for (int c = 0; c < 2; ++c) {
        m.unknownDeaths[c] = int8_t(pos.urnTotal[c] - pos.darkCount[c]);
        m.urnCode[c] = 0;
        for (int sl = 0; sl < NUM_SLOTS; ++sl)
            m.urnCode[c] += pos.urn[c][sl] * UrnRadix[sl];
    }''')
before('    m.material = int16_t(matD);', '''    for (int c = 0; c < 2; ++c) {
        m.unknownDeaths[c] = int8_t(pos.urnTotal[c] - pos.darkCount[c]
                                   + (c != us && cap && type_of(cap) == DARK));
        m.urnCode[c] = int16_t(c == us && revSlot >= 0 ? -UrnRadix[revSlot] : 0);
    }''')
before('    next.m.material = int16_t(prev.m.material', '''    for (int c = 0; c < 2; ++c)
        next.m.urnCode[c] += prev.m.urnCode[c];''')
needle = '    alignas(64) uint8_t x[MAX_W];'
before(needle, (origin/'posterior_eval.inc').read_text())
s = s.replace('pairwise_nnz(acc.v[stm], acc.v[~stm]', 'pairwise_nnz(view[stm], view[~stm]').replace('pairwise(acc.v[stm], acc.v[~stm]', 'pairwise(view[stm], view[~stm]')
s = s.replace('(acc.ps[stm][b] - acc.ps[~stm][b])', '(squareScore[stm] - squareScore[~stm])')
s = s.replace('935 + m.material * 93', '935 + boardMaterial * 93')
s = '#include <cmath>\n' + s
cpp.write_text(s)
