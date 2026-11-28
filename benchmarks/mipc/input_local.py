"""Edit the inputs below, then Run this file with one of the MIPC drivers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
METHOD = "mp2"  # b2plyp, mp2, obdh, obmp2, or pbe0
CASES = ("complex",)  # Select from complex, cation, ligands for this method.
BASIS = None  # quick: sto-3g; job: the basis for each selected job's driver
GRID = None  # quick: 0; job: the driver's default
THREADS = 2
MAX_MEMORY_MB = 3000


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if METHOD not in ("b2plyp", "mp2", "obdh", "obmp2", "pbe0"):
        raise SystemExit("Choose METHOD = b2plyp, mp2, obdh, obmp2 or pbe0.")
    if not CASES or any(case not in ("complex", "cation", "ligands") for case in CASES):
        raise SystemExit("Select one or more of complex, cation and ligands in CASES.")
    env = {"JOB_HPC_LOCAL_MAX_MEMORY": run.max_memory}
    basis = BASIS or ("sto-3g" if run.quick else None)
    if basis:
        env["JOB_HPC_LOCAL_BASIS"] = basis
    grid = (0 if run.quick else None) if GRID is None else GRID
    for case in CASES:
        if run.launch(f"methods/{METHOD}/{case}.py", overrides=env, grid=grid):
            break
    return run.finish()


if __name__ == "__main__":
    sys.exit(main())
