"""Collect completed arena summaries without pooling unrelated candidates or time controls."""
import csv
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=root,
                        check=True, stdout=subprocess.PIPE).stdout.decode().split("\0")
writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
writer.writerow(["directory", "budget", "pairs", "wins", "draws", "losses", "technical", "wins_per_scheduled"])
for name in sorted(set(listed)):
    path = root / name
    if path.name != "summary.json" or not path.is_file():
        continue
    summary = json.loads(path.read_text())
    if "scheduled" not in summary or not path.with_name("manifest.json").is_file():
        continue
    manifest = json.loads(path.with_name("manifest.json").read_text())
    budget = manifest.get("go")
    if budget is None and "initial_ms" in manifest:
        budget = f'Fischer {manifest["initial_ms"]}ms + {manifest["increment_ms"]}ms/move'
    writer.writerow([path.parent.relative_to(root), budget or "see manifest", manifest["pairs"],
                     summary["wins"], summary["draws"], summary["losses"], summary["technical"],
                     f'{summary["wins"] / summary["scheduled"]:.4%}'])
