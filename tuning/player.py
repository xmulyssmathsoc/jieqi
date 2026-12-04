#!/usr/bin/env python3
"""UCI player using the search profile selected in tuning/."""

import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
engine = Path(os.environ.get("JIEQI_SEARCH_ENGINE", HERE.parent / ".cache/AB-JChess-20261127/abjchess-android-x86_64"))
profile = os.environ.get("JIEQI_SEARCH_PROFILE", "selective")
options = json.loads((HERE / "profiles.json").read_text())[profile]
with subprocess.Popen([engine], stdin=subprocess.PIPE) as process:
    try:
        for key, value in options.items():
            process.stdin.write(f"setoption name {key} value {value}\n".encode())
        process.stdin.flush()
        for command in sys.stdin.buffer:
            process.stdin.write(command)
            process.stdin.flush()
            if command.strip() == b"quit":
                break
    except BrokenPipeError:
        pass
    finally:
        process.stdin.close()
    sys.exit(process.wait())
