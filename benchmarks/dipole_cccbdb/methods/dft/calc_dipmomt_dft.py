#!/usr/bin/env python3
"""DFT/double-hybrid dipoles at CCCBDB experimental geometries."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.dipole_cccbdb.tools.cccbdb_driver import main

if __name__ == '__main__':
    sys.exit(main(['pbe0', 'b3lyp', 'b2plyp']))
