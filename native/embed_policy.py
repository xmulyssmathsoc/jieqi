"""Export the repository's trained quiet policy to a C++ header."""
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
if len(data["weights"]) != 2248 or data["scale"] != 256:
    raise ValueError("Unexpected quiet-policy shape or quantization")
values = ",".join(str(w) for w in data["weights"])
Path(sys.argv[2]).write_text("namespace jq::policy { inline constexpr int weights[] = {" + values + "}; }\n")
