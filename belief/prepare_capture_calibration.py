"""Apply a learned calibration to the value of a private capture announcement."""
import json
from pathlib import Path
import sys

a = Path(__file__).with_name("capture-calibration.json")
factor = float(json.loads(a.read_text())["selected"]["scale"])
src = Path(sys.argv[1]) / "abjchess/src/search.cpp"
s = src.read_text()
def replace(old, new):
    global s
    if s.count(old) != 1:
        raise RuntimeError(f"Unexpected count for {old!r}")
    s = s.replace(old, new)
replace("double informed = 0, blind = 0;", "double informed = 0, blind = 0, opaque = 0;")
replace("blind += mass * (bestBlind - 0.5);",
        "blind += mass * (bestBlind - 0.5);\n                    opaque += mass * (v2e(ranking[0].first) - 0.5);")
replace("    captureMax = std::max(captureMax, cp);", f"""    const int calibrated = cp + int(std::lround({factor} *
            (int(e2v_r(std::clamp(0.5 + blind, eMin, eMax)))
            - int(e2v_r(std::clamp(0.5 + opaque, eMin, eMax))))));
    captureMax = std::max(captureMax, std::abs(calibrated));""")
replace("captureCache.emplace_back(capture, cp);", "captureCache.emplace_back(capture, calibrated);")
replace("    return cp;\n}\n\nValue Worker::child(", "    return calibrated;\n}\n\nValue Worker::child(")
replace("std::min(Value(VALUE_KNOWN_WIN - 1), Value(v + bonus))",
        "std::clamp(Value(v + bonus), Value(-VALUE_KNOWN_WIN + 1), Value(VALUE_KNOWN_WIN - 1))")
src.write_text(s)
