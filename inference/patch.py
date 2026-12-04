"""Inject a move-observation likelihood only into the current mover's root reveal average."""
from pathlib import Path
import sys
src = Path(sys.argv[1])/"abjchess/src"
p=src/"search.h"
s=p.read_text().replace("struct Limits {","extern int g_rootChance[6];\n\nstruct Limits {")
p.write_text(s)
p=src/"search.cpp";s=p.read_text()
s=s.replace("int g_ttWays = 1;", "int g_rootChance[6]{};\nint g_ttWays = 1;")
start=s.index("    int slots[NUM_SLOTS], cnt[NUM_SLOTS]")
end=s.index("Value Worker::qsearch",start)
snippet=s[start:end]
snippet=snippet.replace("p.urnTotal[us]", "chanceTotal")
needle="    for (int sl = 0; sl < NUM_SLOTS; ++sl)"
insert='''    int weight[NUM_SLOTS];
    int chanceTotal = 0;
    for (int sl = 0; sl < NUM_SLOTS; ++sl) {
        weight[sl] = (ply == 0 && g_rootChance[0] >= 0
                        && (g_rootChance[0] || g_rootChance[1] || g_rootChance[2] || g_rootChance[3]
                            || g_rootChance[4] || g_rootChance[5])) ? g_rootChance[sl] : p.urn[us][sl];
        chanceTotal += weight[sl];
    }
'''
snippet=snippet.replace("p.urn[us][sl]", "weight[sl]").replace(needle,insert+needle,1)
s=s[:start]+snippet+s[end:]
s=s.replace('if (!excl) TT.store(tte, tkey(), value_to_tt(bestValue, ply), b, depth, best, rawEval);','''if (!excl && !(root && (g_rootChance[0] || g_rootChance[1] || g_rootChance[2] ||
                            g_rootChance[3] || g_rootChance[4] || g_rootChance[5])))
        TT.store(tte, tkey(), value_to_tt(bestValue, ply), b, depth, best, rawEval);''')
p.write_text(s)
p=src/"uci.cpp";s=p.read_text()
needle='else if (cmd == "ucinewgame")'
s=s.replace(needle,'''else if (cmd == "beliefweights") {
            engine.wait();
            for (int& w : g_rootChance) { w = 0; is >> w; }
        }
        '''+needle)
p.write_text(s)
