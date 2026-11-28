"""Edit the inputs below, then Run this file to calculate aldehyde CL locally."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"  # quick or job
METHOD = "obdh"  # mp2 or obdh
BASIS = None  # quick: sto-3g; job: cc-pvdz
XYZ = None  # Relative to this benchmark or an absolute path.
CHARGE = None  # quick: 0; job: 1
SPIN = None  # quick: 0; job: 1 (N_alpha - N_beta)
ACTIVE_COUNTS = None  # quick: (3,); job: all configured active regions
SHELLS = (0, 1)  # 0 = No CL
ALPHA = (0.5, 0.4)
XC_ENV = None  # MP2 uses B3LYP by default. OBDH derives its XC from ALPHA.
THREADS = 2
MAX_MEMORY_MB = 3000


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if METHOD not in ("mp2", "obdh"):
        raise SystemExit("Choose METHOD = 'mp2' or 'obdh'.")
    job_xyz = "aldehyde_C45_3.0R0.xyz" if METHOD == "mp2" else "aldehyde_C45_1.4R0.xyz"
    default_xyz = "aldehyde.xyz" if run.quick else job_xyz
    xyz = run.require_input(XYZ or f"inputs/{default_xyz}")
    basis = BASIS or ("sto-3g" if run.quick else "cc-pvdz")
    charge = int(not run.quick) if CHARGE is None else CHARGE
    spin = int(not run.quick) if SPIN is None else SPIN
    counts = ((3,) if run.quick else ()) if ACTIVE_COUNTS is None else ACTIVE_COUNTS
    args = ["--xyz", xyz, "--basis", basis, "--charge", charge, "--spin", spin,
            "--output", run.output_dir / f"{METHOD}_aldehyde_cl.json",
            "--shells", *SHELLS, *run.resources]
    if counts:
        args.extend(("--active-counts", *counts))
    if METHOD == "obdh":
        args.extend(("--alpha", *ALPHA))
    if XC_ENV is not None or METHOD == "mp2":
        args.extend(("--xc-env", XC_ENV or "b3lyp"))
    return run.launch(f"methods/{METHOD}/{METHOD}.py", *args)


if __name__ == "__main__":
    sys.exit(main())
