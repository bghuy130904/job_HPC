"""Edit the inputs below, then Run this file for counterpoise interaction energies."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
METHOD = "obmp2"  # mp2, obmp2, or ccsdt
BASIS = None  # quick: sto-3g; job: def2-QZVPPD or aug-cc-pvdz (ccsdt)
R_VALUES = None  # quick: (1.0,); job: all R/R0 values in the geometry JSON
GEOMETRY = "inputs/aad.json"
REFERENCE = "uhf"  # CCSD(T) only
FROZEN = 0  # CCSD(T) only
THREADS = 2
MAX_MEMORY_MB = 3000


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if METHOD not in ("mp2", "obmp2", "ccsdt"):
        raise SystemExit("Choose METHOD = 'mp2', 'obmp2' or 'ccsdt'.")
    ccsdt = METHOD == "ccsdt"
    job_basis = "aug-cc-pvdz" if ccsdt else "def2-QZVPPD"
    values = ((1.0,) if run.quick else ()) if R_VALUES is None else R_VALUES
    geometry = run.require_input(GEOMETRY)
    if not values:
        values = json.loads(geometry.read_text(encoding="utf-8"))["R_VALUES"]
    env = dict(BASIS=BASIS or ("sto-3g" if run.quick else job_basis),
               MEMORY=run.max_memory, RUN_DIR=run.output_dir, R=json.dumps(values))
    if ccsdt:
        env.update(GEOMETRY_FILE=geometry, REFERENCE=REFERENCE, FROZEN=FROZEN)
    else:
        env.update(INPUT_FILE=geometry, METHOD=METHOD,
                   CSV_FILE=run.output_dir / "interaction_energies.csv",
                   XLSX_FILE=run.output_dir / "interaction_energies.xlsx",
                   CONVERGENCE_FILE=run.output_dir / "convergence.csv",
                   LOG_DIR=run.output_dir / "logs")
    return run.launch(f"methods/{'ccsdt' if ccsdt else 'obmp2'}/intE.py", overrides=env)


if __name__ == "__main__":
    sys.exit(main())
