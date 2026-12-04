"""Insert the posterior control variate into the pinned upstream solver."""
from pathlib import Path
import sys
root = Path(sys.argv[1])
src = root / 'abjchess/src/search.cpp'
s = src.read_text()
before = '        // Further full-depth identities'
assert s.count(before) == 1
snippet = Path(__file__).with_name('stratify.inc').read_text()
s = s.replace(before, '        double stratWeight = -1.0, stratOffset = 0.0;\n' + snippet + '\n' + before)
s = s.replace('const double c = rhoPct >= 100', 'double c = rhoPct >= 100').replace('const double off = jqm::fma(1.0 - c', 'double off = jqm::fma(1.0 - c')
before = '        const double a = (v2e(alpha) - off) / c, b = (v2e(beta) - off) / c;'
assert s.count(before) == 1
s = s.replace(before, '        if (stratWeight >= 0) { c = stratWeight; off = stratOffset; }\n' + before)
src.write_text(s)
