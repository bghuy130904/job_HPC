#!/usr/bin/env python3
"""Compatibility alias; the v1 implementation is run_sie_v1.py."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.sie4x4.tools import run_sie_v1 as _v1

if __name__ == "__main__":
    sys.exit(_v1.main())
else:
    sys.modules[__name__] = _v1
