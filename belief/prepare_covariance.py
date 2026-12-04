"""Insert a learned correlated reveal residual into the official chance search."""
import json
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
model = json.loads((here/'reveal-weights.json').read_text())
def array(values):
    return '{' + ','.join(array(x) if isinstance(x,list) else format(x,'.17g') for x in values) + '}'
snippet = (here/'covariance.inc').read_text().replace('@MEAN@',array(model['fitted_mean'])).replace('@COVARIANCE@',array(model['fitted_covariance']))
src = Path(sys.argv[1]) / 'abjchess/src/search.cpp'
s = src.read_text()
def replace(old,new):
    global s
    if s.count(old) != 1:
        raise ValueError(old)
    s = s.replace(old,new)
before = '        // Further full-depth identities'
replace(before,'        double stratWeight = -1.0, stratOffset = 0.0;\n' + snippet + '\n' + before)
replace('const double c = rhoPct >= 100','double c = rhoPct >= 100')
replace('const double off = jqm::fma(1.0 - c','double off = jqm::fma(1.0 - c')
before = '        const double a = (v2e(alpha) - off) / c, b = (v2e(beta) - off) / c;'
replace(before,'        if (stratWeight >= 0) { c = stratWeight; off = stratOffset; }\n' + before)
src.write_text(s)
