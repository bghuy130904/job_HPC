#!/usr/bin/env python3
"""Compatibility entry point; shared protocol lives in tools/run_dipole.py."""
from pathlib import Path
import sys
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.dipole_152.tools.run_dipole import main

if __name__ == '__main__':
    sys.exit(main(['uhf', 'ump2', 'obmp2', 'obdh']))
