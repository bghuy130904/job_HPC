"""Edit the inputs below, then Run this file for embedded OBMP2 on retinal."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
BASIS = None  # quick: sto-3g; job: def2-tzvp
GRID = None  # quick: 0; job: the driver's default
THREADS = 2
MAX_MEMORY_MB = 3000


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    basis = BASIS or ("sto-3g" if run.quick else "def2-tzvp")
    grid = (0 if run.quick else None) if GRID is None else GRID
    env = dict(JOB_HPC_LOCAL_BASIS=basis, JOB_HPC_LOCAL_MAX_MEMORY=run.max_memory)
    return run.launch("methods/obmp2/obdh.py", overrides=env, grid=grid)


if __name__ == "__main__":
    sys.exit(main())
