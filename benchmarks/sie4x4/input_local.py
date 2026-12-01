"""Edit the inputs below, then Run this file for SIE4x4."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.local_run import LocalRun

PROFILE = "quick"
MODE = "scaling_v1"  # scaling_v2, dft, scaling_v1, or standard
METHODS = None  # The selected mode's default method list.
ALPHA_PAIRS = ((0.6, 0.4),)  # Each pair corresponds to one local scaling task.
SYSTEMS = ("H2O_2_plus",)  # quick: ("He2_plus",); job: all systems
POINTS = ("R_1.75",)  # quick: ("R_1.0",); job: all distances and DL
BASIS = "aug-cc-pVDZ"  # quick: 6-31g; job: aug-cc-pVDZ
GRID = 4
NEIGHBOR_STEP = 0.1  # scaling_v2 job profile
MERGE = None  # scaling_v2: skip for quick, summarize for job
PLOTS = True  # Generate the scaling summary plots if MERGE requests a summary.
THREADS = 6
MAX_MEMORY_MB = 8000

DRIVERS = {
    "scaling_v2": ("methods/obdh/calc_OBDH_scaling.py", ("obdh", "obdh_1st")),
    "dft": ("methods/dft/calc_DFT.py", ("dh_matched",)),
    "scaling_v1": ("methods/obdh/calc_OBDH.py", ("obdh", "dh_matched")),
    "standard": ("tools/run_sie_standard.py", ("uhf", "ump2", "pbe0", "obmp2", "obdh")),
}


def main():
    run = LocalRun(__file__, PROFILE, THREADS, MAX_MEMORY_MB)
    if MODE not in DRIVERS:
        raise SystemExit(f"Choose MODE from {', '.join(DRIVERS)}.")
    if not ALPHA_PAIRS or len(set(ALPHA_PAIRS)) != len(ALPHA_PAIRS):
        raise SystemExit("Provide at least one distinct alpha pair.")
    driver, job_methods = DRIVERS[MODE]
    systems = (("He2_plus",) if run.quick else ()) if SYSTEMS is None else SYSTEMS
    points = (("R_1.0",) if run.quick else ()) if POINTS is None else POINTS
    methods = job_methods if METHODS is None else METHODS
    scaling = MODE == "scaling_v2"
    args = ["--input", run.require_input("inputs/input.json"), "--methods", *methods,
            "--basis", BASIS or ("6-31g" if run.quick else "aug-cc-pVDZ"),
            "--grid", GRID, "--threads", run.threads]
    if scaling or MODE == "standard":
        args.extend(("--max-memory", run.max_memory))
    if systems:
        args.extend(("--systems", *systems))
    if points:
        args.extend(("--points", *points))
    if scaling:
        args.extend(("--ob-init", "uhf", "dft"))
        if run.quick:
            args.extend(("--scf-policy", "standard", "--neighbor-mode", "off",
                         "--ob-restarts", 0, "--ob-probe-directions", 0))
        else:
            args.extend(("--scf-policy", "multiguess",
                         "--ob-restarts", 2, "--ob-restart-angle", 0.05,
                         "--ob-probe-directions", 2, "--neighbor-mode", "auto",
                         "--neighbor-root", run.output_dir, "--neighbor-step", NEIGHBOR_STEP,
                         "--prepare-neighbor", "--scf-cycles", 200, "--scf-tol", 1e-9,
                         "--scf-grad-tol", 1e-6, "--ob-cycles", 300, "--ob-tol", 1e-6))
            if {"obdh", "obdh_1st"}.issubset(methods):
                args.append("--confirm-c1-c4")
    for ax, ac in ALPHA_PAIRS:
        case = f"recalc_obdh_({ax},{ac})" if scaling else f"alpha_{ax}_{ac}"
        run.launch(driver, "--outdir", run.output_dir / case, "--alpha", ax, ac, *args)
    if scaling and (not run.quick if MERGE is None else MERGE):
        plot_args = () if PLOTS else ("--no-plots",)
        run.launch("tools/summarize_sie_v2.py", "--root", run.output_dir, *plot_args,
                   overrides={"MPLBACKEND": "Agg"})
    return run.finish()


if __name__ == "__main__":
    sys.exit(main())
