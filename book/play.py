"""UCI opening policy in front of a supplied native engine."""
import argparse
from pathlib import Path
import subprocess
import sys
from .policy import POLICY, load, lookup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", type=Path, default=POLICY)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- executable [args...]")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("an engine command is required")
    entries = load(args.book)
    position = ""
    child = subprocess.Popen(command, stdin=subprocess.PIPE, text=True, bufsize=1)
    try:
        for line in sys.stdin:
            tokens = line.strip().split()
            if not tokens:
                continue
            if tokens[0] == "position":
                position = " ".join(tokens)
            elif tokens[0] == "ucinewgame":
                position = ""
            elif tokens[0] == "go" and not {"infinite", "perft", "mate", "ponder", "searchmoves"}.intersection(tokens):
                move = lookup(position, entries)
                if move:
                    print(f"info string opening policy hit {move}", flush=True)
                    print("bestmove " + move, flush=True)
                    continue
            child.stdin.write(line)
            child.stdin.flush()
            if tokens[0] == "quit":
                break
    finally:
        child.stdin.close()
        try:
            status = child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            child.kill()
            status = child.wait()
    return status


if __name__ == "__main__":
    sys.exit(main())
