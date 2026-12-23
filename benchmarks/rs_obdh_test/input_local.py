"""Edit the inputs below, then run this file with the pyCMF-v1 interpreter."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
SYSTEMS = None  # quick: He2_plus; job: He2_plus, He2 and Ne2
DISTANCES = None  # quick: 1.08 and 3.0 Angstrom; job: full grid
METHODS = ("obdh", "lc_obdh", "lc_obdh_lr_corr", "lc_obdh_sr_lyp", "rs_obdh", "ccsd_t")
ALPHA = (0.53, 0.27)
OMEGA = 0.3
BASIS = "aug-cc-pvtz"
GRID = 4
THREADS = 2
MAX_MEMORY_MB = 3000
DRIVER = "methods/obdh/calc_OBDH_standard.py"


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    systems = SYSTEMS or (("He2_plus",) if run.quick else ("He2_plus", "He2", "Ne2"))
    distances = (
        (1.08, 3.0)
        if DISTANCES is None and run.quick and SYSTEMS is None
        else DISTANCES
    )
    args = [
        "--input",
        run.require_input("inputs/stretch_inputs.json"),
        "--outdir",
        run.output_dir,
        "--methods",
        *METHODS,
        "--basis",
        BASIS,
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
