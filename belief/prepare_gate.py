"""Use the learned gate to select live-urn features during search."""
import json
from pathlib import Path
import sys

params = json.loads(Path(__file__).with_name("gate.json").read_text())["selected"]
src = Path(sys.argv[1]) / "abjchess/src/hnnue.cpp"
s = src.read_text()
anchor = '    if (!m.unknownDeaths[color]) continue;'
if s.count(anchor) != 1:
    raise RuntimeError('Live-urn implementation missing')
s = s.replace(anchor, f'    if (m.dark > {int(params["max_dark"])} || '
              f'm.unknownDeaths[0] + m.unknownDeaths[1] < {int(params["min_missing"])}) break;\n' + anchor)
src.write_text(s)

search = src.with_name("search.cpp")
s = search.read_text()
old = "const bool skipRep = P_ChanceMixSkip &&"
if s.count(old) != 1:
    raise RuntimeError("Unexpected chance probe implementation")
search.write_text(s.replace(old, "const bool skipRep = !(mixCall && ply == 0 && depth >= 2 && n > 1) && P_ChanceMixSkip &&"))
