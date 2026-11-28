"""Edit the inputs below, then Run this file for dipoles along a bond scan."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
FAMILY = "obdh"  # ccsd, dft, or obdh
METHODS = None  # None uses the method list from the selected job.
SYSTEMS = None  # quick: ("FH",); job: ("FCl",) for CCSD, both otherwise
DISTANCES = None  # quick: (0.75, 1.0) Angstrom; job: the full grid
BASIS = None  # quick: sto-3g; job: the driver's per-element bases
THREADS = 2
MAX_MEMORY_MB = 3000

JOB_METHODS = {
    "ccsd": ("ccsd", "ccsd_t"),
    "dft": ("pbe0", "b3lyp", "b2plyp", "b2gpplyp", "pbe0dh", "pbeqidh"),
    "obdh": ("uhf", "ump2", "obmp2", "obdh"),
}


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if FAMILY not in JOB_METHODS:
        raise SystemExit("Choose FAMILY = ccsd, dft or obdh.")
    job_systems = ("FCl",) if FAMILY == "ccsd" else ("FH", "FCl")
    systems = (("FH",) if run.quick else job_systems) if SYSTEMS is None else SYSTEMS
    if not systems or set(systems) - {"FH", "FCl"}:
        raise SystemExit("Choose FH, FCl, or both in SYSTEMS.")
    distances = ((0.75, 1.0) if run.quick else ()) if DISTANCES is None else DISTANCES
    basis = BASIS or ("sto-3g" if run.quick else None)
    methods = JOB_METHODS[FAMILY] if METHODS is None else METHODS
    args = ["--input", run.require_input("inputs/dissociation_inputs.json"),
            "--ref-json", run.require_input("references/dissociation_reference.json"),
            "--outdir", run.output_dir, "--max-memory", run.max_memory, "--methods", *methods]
    if basis:
        args.extend(("--basis", basis))
    if distances:
        args.extend(("--distances", *distances))
    if len(systems) == 1:
        args.extend(("--system", systems[0]))
    return run.launch(f"methods/{FAMILY}/calc_dissociation.py", *args)


if __name__ == "__main__":
    sys.exit(main())
