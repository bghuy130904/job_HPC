"""Edit the inputs below, then Run this file for dipole_152."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun, run_dipole

PROFILE = "quick"
DATASET = "sp"  # sp or nsp
FAMILY = "obdh"  # ccsd, dft, or obdh
METHODS = None  # None uses the method list from the selected job.
MOLECULES = None  # quick: AlH2 (sp) or HF (nsp); job: all molecules
BASIS = None  # quick: sto-3g; job: aug-cc-pCVQZ
ALPHA = None  # job defaults: (0.50, 0.90) for obdh/sp; otherwise (0.53, 0.39)
ESTIMATOR = None  # det, dm, ff, or both; None uses the selected job default.
FIELDS = (1e-4,)
SCF_POLICY = None  # quick: standard; job: multiguess
THREADS = 2
MAX_MEMORY_MB = 3000


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if DATASET not in ("sp", "nsp") or FAMILY not in ("ccsd", "dft", "obdh"):
        raise SystemExit("Choose DATASET = sp or nsp and FAMILY = ccsd, dft or obdh.")
    return run_dipole(run, DATASET, FAMILY, basis=BASIS, methods=METHODS,
                      molecules=MOLECULES, alpha=ALPHA, estimator=ESTIMATOR,
                      scf_policy=SCF_POLICY, fields=FIELDS)


if __name__ == "__main__":
    sys.exit(main())
