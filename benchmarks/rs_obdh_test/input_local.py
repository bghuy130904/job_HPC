"""Edit the inputs below, then run this file with the pyCMF-v1 interpreter."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
SYSTEMS = None  # quick: He2_plus; job: all three systems
DISTANCES = None  # quick: 1.08 and 3.0 Angstrom; job: full grid
METHODS = ("obdh", "lc_obdh", "rs_obdh", "ccsd_t")
ALPHA = (0.53, 0.27)
OMEGA = 0.3
BASIS = None  # quick: 6-31g; job: aug-cc-pvdz
GRID = 4
THREADS = 2
MAX_MEMORY_MB = 3000
DRIVER = "methods/obdh/calc_OBDH_standard.py"


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    systems = ("He2_plus",) if SYSTEMS is None and run.quick else SYSTEMS
    distances = (
        (1.08, 3.0)
        if DISTANCES is None and run.quick and SYSTEMS is None
        else DISTANCES
    )
    basis = BASIS or ("6-31g" if run.quick else "aug-cc-pvdz")
    args = [
        "--input",
        run.require_input("inputs/stretch_inputs.json"),
        "--outdir",
        run.output_dir,
        "--methods",
        *METHODS,
        "--basis",
        basis,
        "--grid",
        GRID,
        "--alpha",
        *ALPHA,
        "--omega",
        OMEGA,
        *run.resources,
    ]
    if systems:
        args.extend(("--system", *systems))
    if distances:
        args.extend(("--distances", *distances))
    if run.launch(DRIVER, *args):
        return run.finish()
    return run.launch(DRIVER, "--outdir", run.output_dir, "--merge")


if __name__ == "__main__":
    sys.exit(main())
