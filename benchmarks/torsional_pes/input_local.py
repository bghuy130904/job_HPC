"""Edit the inputs below, then Run this file for the torsional PES."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
METHOD = "obdh"  # mp2 or obdh
MOLECULES = None  # quick: ethanol; job: ethanol and 1-butanol
ANGLES = None  # quick: (0, 60, 180); job: all angles from scan.json
SHELLS = None  # quick: (1,); job: (1, 2, 3)
BASIS = None  # quick: sto-3g; job: 6-311++G(2d,p)
ALPHA = (0.5, 0.4)
XC_ENV = None  # MP2 uses B3LYP by default.
THREADS = 2
MAX_MEMORY_MB = 3000


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if METHOD not in ("mp2", "obdh"):
        raise SystemExit("Choose METHOD = 'mp2' or 'obdh'.")
    molecules = (("ethanol",) if run.quick else ("ethanol", "1-butanol")) if MOLECULES is None else MOLECULES
    angles = ((0, 60, 180) if run.quick else ()) if ANGLES is None else ANGLES
    shells = ((1,) if run.quick else (1, 2, 3)) if SHELLS is None else SHELLS
    basis = BASIS or ("sto-3g" if run.quick else "6-311++G(2d,p)")
    args = ["--config", run.require_input("inputs/scan.json"), "--basis", basis,
            "--output-dir", run.output_dir, "--shells", *shells, *run.resources]
    if angles:
        args.extend(("--angles", *angles))
    if METHOD == "obdh":
        args.extend(("--alpha", *ALPHA))
    if XC_ENV is not None or METHOD == "mp2":
        args.extend(("--xc-env", XC_ENV or "b3lyp"))
    for name in molecules:
        if run.launch(f"methods/{METHOD}/{METHOD}.py", "--molecule", name, *args):
            break
    return run.finish()


if __name__ == "__main__":
    sys.exit(main())
