#!/usr/bin/env python3
"""Entry point for the explicitly versioned SIE scaling_v2 protocol."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.sie4x4.tools.run_sie_v2 import main

if __name__ == '__main__':
    sys.exit(main())
