"""Check the native engine sees original clocks, a learned horizon and stable search state."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class UciForwarding(unittest.TestCase):
    def test_private_clock_policy(self):
        wrapper=Path(__file__).resolve().with_name("play")
        with tempfile.TemporaryDirectory() as raw:
            child=Path(raw)/"observe"
            child.write_text("#!/usr/bin/env python3\nimport sys\nfor line in sys.stdin:\n print(line.strip(),flush=True)\n")
            child.chmod(0o755)
            commands=["uci","isready","position startpos","go wtime 5020 btime 5011 winc 50 binc 50",
                      "position startpos moves a3a4N a6a5b","go wtime 4530 btime 4610 winc 50 binc 50 movestogo 3",
                      "go nodes 1000","quit"]
            result=subprocess.run([wrapper],input="\n".join(commands)+"\n",capture_output=True,text=True,
                                  env={**os.environ,"JIEQI_TIME_ENGINE":str(child)},check=True)
            received=result.stdout.splitlines()
            self.assertEqual([s for s in received if s.startswith("setoption")],
                             ["setoption name TmInc value 100","setoption name TmFall value 100"])
            self.assertIn("go wtime 5020 btime 5011 winc 50 binc 50 movestogo 17",received)
            self.assertIn(commands[5],received)
            self.assertIn("go nodes 1000",received)


if __name__=="__main__":
    unittest.main()
