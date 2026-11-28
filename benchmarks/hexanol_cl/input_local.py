"""Edit the inputs below, then Run this file to calculate hexanol CL locally."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
METHOD = "obdh"  # mp2 or obdh
BASIS = None  # quick: sto-3g; job: aug-cc-pvqz
XYZ = "inputs/input.xyz"
ACTIVE_COUNTS = None  # quick: (2,); job: all configured active regions
SHELLS = None  # quick: (0, 1); job: (0, 1, 2, 3)
ALPHA = (0.5, 0.4)
XC_ENV = None  # MP2 defaults to B3LYP.
THREADS = 2
MAX_MEMORY_MB = 3000


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if METHOD not in ("mp2", "obdh"):
        raise SystemExit("Choose METHOD = 'mp2' or 'obdh'.")
    counts = ((2,) if run.quick else ()) if ACTIVE_COUNTS is None else ACTIVE_COUNTS
    shells = ((0, 1) if run.quick else (0, 1, 2, 3)) if SHELLS is None else SHELLS
    basis = BASIS or ("sto-3g" if run.quick else "aug-cc-pvqz")
    args = ["--xyz", run.require_input(XYZ), "--basis", basis,
            "--output", run.output_dir / f"{METHOD}_hexanol_cl.json",
            "--shells", *shells, *run.resources]
    if counts:
        args.extend(("--active-counts", *counts))
    if METHOD == "obdh":
        args.extend(("--alpha", *ALPHA))
    if XC_ENV is not None or METHOD == "mp2":
        args.extend(("--xc-env", XC_ENV or "b3lyp"))
    return run.launch(f"methods/{METHOD}/{METHOD}.py", *args)


if __name__ == "__main__":
    sys.exit(main())
