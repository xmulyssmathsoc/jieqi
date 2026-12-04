"""Run a seed and output path supplied by the caller, recording native belief diagnostics."""
from confirm import ObservedEngine, match


if __name__ == "__main__":
    match.Engine = ObservedEngine
    raise SystemExit(match.main())
