#!/usr/bin/env python3
"""Run standard SIE DFT and double-hybrid calculations."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.sie4x4.tools.run_sie_standard import main

if __name__ == '__main__':
    sys.exit(main(['pbe', 'pbe0', 'b3lyp', 'b2plyp', 'dh_matched']))
