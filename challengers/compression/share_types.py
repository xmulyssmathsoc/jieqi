"""Emit auxiliary evaluator source with primary accumulator and move-delta types."""
import re
import sys
from pathlib import Path

src = Path(sys.argv[1])
h = (src / "hnnue.h").read_text().replace('#include "position.h"', '#include "hnnue.h"\n#include "position.h"')
h = h.replace("namespace jq::hnn", "namespace jq::aux_hnn")
for name, start in (("Meta", "struct Meta"), ("Acc", "struct alignas(64) Acc"), ("Delta", "struct Delta")):
    h, count = re.subn(re.escape(start) + r" \{.*?\n\};", f"using hnn::{name};", h, flags=re.S)
    if count != 1:
        raise ValueError(f"Upstream layout changed at {name}")
(src / "aux_hnn.h").write_text(h)
impl = (src / "hnnue.cpp").read_text().replace('"hnnue.h"', '"aux_hnn.h"')
# Shared accumulator types resolve to the original hnn namespace under ADL.
impl = impl.replace("    refresh(pos, acc);", "    aux_hnn::refresh(pos, acc);")
impl = impl.replace("int64_t(runtime_value(acc, stm))", "int64_t(aux_hnn::runtime_value(acc, stm))")
(src / "aux_hnn.cpp").write_text(impl.replace("namespace jq::hnn", "namespace jq::aux_hnn"))
