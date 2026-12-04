"""Add a root private-capture value-of-information estimator to the stock solver."""
from pathlib import Path
import sys
src = Path(sys.argv[1]) / 'abjchess/src/search.cpp'
s = src.read_text()
decl = '    Value child(Move m, Value alpha, Value beta, int depth, int ply, bool pvNode, bool cutNode, int qply);'
s = s.replace(decl, decl + '\n' + decl.replace('child(', 'child_raw(') + '''
    int capture_information(Move capture);
    std::vector<std::pair<Move, int>> captureCache;
    int captureEvals = 0, captureMax = 0;
    int64_t captureUs = 0;''')
tag = 'Value Worker::child(Move m,'
assert s.count(tag) == 1
s = s.replace(tag, Path(__file__).with_name('private_capture.inc').read_text() + '\nValue Worker::child_raw(Move m,')
s = s.replace('        w->pos = root;', '''        w->pos = root;
        w->captureCache.clear();
        w->captureEvals = w->captureMax = 0;
        w->captureUs = 0;''')
s = s.replace('    res.nodes = m.total_nodes();', '''    if (std::getenv("JIEQI_CAPTURE_TRACE"))
        std::fprintf(stderr, "capture-information moves %zu evals %d max_cp %d us %lld\\n",
                     m.captureCache.size(), m.captureEvals, m.captureMax, (long long)m.captureUs);
    res.nodes = m.total_nodes();''')
src.write_text(s)
