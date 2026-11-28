"""Run a benchmark driver locally with the Python that opened its input file."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]


class LocalRun:
    def __init__(self, input_file, profile, threads, max_memory):
        self.benchmark_dir = Path(input_file).resolve().parent
        parser = argparse.ArgumentParser(description=f"Local input for {self.benchmark_dir.name}")
        parser.add_argument("--profile", choices=("quick", "job"), default=profile)
        parser.add_argument("--threads", type=int, default=threads)
        parser.add_argument("--max-memory", type=int, default=max_memory, metavar="MB")
        parser.add_argument("--output-dir", type=Path, help="A new directory for this run.")
        parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
        args = parser.parse_args()
        if min(args.threads, args.max_memory) <= 0:
            parser.error("Threads and memory must be positive.")
        self.quick = args.profile == "quick"
        self.dry_run = args.dry_run
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        default_dir = REPO / "results" / self.benchmark_dir.name / "local" / stamp
        self.output_dir = (args.output_dir or default_dir).resolve()
        self.threads = args.threads
        self.max_memory = args.max_memory
        self.resources = ("--threads", self.threads, "--max-memory", self.max_memory)
        self._started = False
        self._failed = False

    def require_input(self, path):
        path = Path(path).expanduser()
        if not path.is_absolute():
            path = self.benchmark_dir / path
        if not self.dry_run and not path.is_file():
            raise SystemExit(f"Input file missing: {path}. Set the path in the local input file.")
        return path.resolve()

    def launch(self, script, *arguments, overrides=None, grid=None):
        """Run one driver in the new output directory and tee its stdout/stderr."""
        path = self.benchmark_dir / script
        if not path.is_file():
            raise SystemExit(f"Benchmark driver missing: {path}")
        command = [sys.executable, "-u", str(path), *map(str, arguments)]
        overrides = {key: str(value) for key, value in (overrides or {}).items()}
        preview = [*(f"{key}={shlex.quote(value)}" for key, value in overrides.items()),
                   shlex.join(command)]
        if grid is not None:
            preview.insert(0, f"PySCF DFT grid level={grid}")
        invocation = "\n".join([f"Output: {self.output_dir}", *preview])
        print(invocation, flush=True)
        if self.dry_run:
            return 0

        if not self._started:
            try:
                self.output_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                raise SystemExit(f"Choose a new output directory: {self.output_dir}") from None
            self._started = True
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("SLURM_") and key != "PYTHONPATH"}
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = str(self.threads)
        env.update(PYSCF_MAX_MEMORY=str(self.max_memory), PYTHONIOENCODING="utf-8")
        env.update(overrides)

        log_path = self.output_dir / "local.log"
        with TemporaryDirectory(prefix="pyscf-", dir=self.output_dir) as scratch:
            env.update(TMPDIR=scratch, TMP=scratch, TEMP=scratch,
                       PYSCF_TMPDIR=scratch, PYSCF_SCRATCH=scratch)
            if grid is not None:
                config = Path(scratch) / "pyscf_conf.py"
                config.write_text(f"dft_gen_grid_Grids_level = {int(grid)}\n", encoding="utf-8")
                env["PYSCF_CONFIG_FILE"] = str(config)
            with log_path.open("a", encoding="utf-8", buffering=1) as log:
                log.write(f"\n{invocation}\n")
                with subprocess.Popen(
                    command, cwd=self.output_dir, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                ) as process:
                    stdout = process.stdout
                    assert stdout is not None
                    try:
                        for line in stdout:
                            log.write(line)
                            print(line, end="", flush=True)
                    except KeyboardInterrupt:
                        process.terminate()
                        raise
                    status = process.wait()
                log.write(f"\nExit code {status}\n")
        print(f"Exit code {status}. Log: {log_path}", flush=True)
        self._failed |= status != 0
        return status

    def finish(self):
        return int(self._failed)


DIPOLE_METHODS = {
    "ccsd": ("ccsd", "ccsd_t"),
    "dft": ("pbe0", "b3lyp", "b2plyp"),
    "obdh": ("uhf", "ump2", "obmp2", "obdh"),
}


def run_dipole(run, dataset, family, *, basis=None, methods=None, molecules=None,
               alpha=None, estimator=None, scf_policy=None, fields=(1e-4,)):
    """Map the dipole submit defaults to the existing Python entry points."""
    selected_methods = DIPOLE_METHODS[family] if methods is None else methods
    cccbdb = dataset == "cccbdb"
    ob_sp = family == "obdh" and dataset == "sp"
    job_estimator = {"ccsd": "ff", "dft": "dm",
                     "obdh": "both" if cccbdb or ob_sp else "dm"}[family]
    job_alpha = (0.5, 0.9) if ob_sp else (0.5, 0.4) if cccbdb else (0.53, 0.39)
    job_policy = "standard" if cccbdb else "multiguess"
    if molecules is None:
        molecules = (("AlH2",) if dataset == "sp" else ("HF",)) if run.quick else ()
    if cccbdb:
        json_name, ref_name = "cccbdb_inputs.json", "ref_cccbdb.json"
    else:
        json_name, ref_name = f"{dataset}_inputs.json", f"ref_{dataset}.json"
    entry = f"calc_dipmomt_{family}.py"
    if family == "ccsd" and not cccbdb:
        entry = "calc_dipmomt_ccsd_ff.py"
    args = ["--input", run.require_input(f"inputs/{json_name}"),
            "--ref-json", run.require_input(f"references/{ref_name}"),
            "--outdir", run.output_dir, "--methods", *selected_methods,
            "--basis", basis or ("sto-3g" if run.quick else "aug-cc-pCVQZ"),
            "--alpha", *(job_alpha if alpha is None else alpha),
            "--scf-policy", scf_policy or ("standard" if run.quick else job_policy),
            "--dipole", estimator or job_estimator, "--fields", *fields,
            "--scf-cycles", 200, "--scf-tol", 1e-10 if cccbdb or ob_sp else 1e-12,
            "--scf-grad-tol", 1e-4, "--ob-cycles", 300,
            "--ob-tol", 1e-8 if cccbdb or ob_sp else 1e-10,
            "--grid", 4, "--scf-aux", "none", "--mp2-aux", "auto", *run.resources]
    if molecules:
        args.extend(("--only", *molecules))
    return run.launch(f"methods/{family}/{entry}", *args)
