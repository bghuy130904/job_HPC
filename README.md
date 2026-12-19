# job_HPC — workspace by benchmark

Organized from commit 822fd36915ff16abd392b9af3e16c99b1986dda9. The initial layout commit organized files only. The SIE4x4 follow-up also fixes its guess/selection protocol; see benchmarks/sie4x4/README.md.

## Find a benchmark

| Benchmark | Method folders | Inputs and reference data |
| --- | --- | --- |
| dipole_152 | ccsd, dft, obdh | inputs/sp_inputs.json, inputs/nsp_inputs.json; references/ref_sp.json and ref_nsp.json |
| dipole_cccbdb | ccsd, dft, obdh | 10 NIST experimental geometries in inputs/cccbdb_inputs.json; references/ref_cccbdb.json with source details in cccbdb_sources.json; reuses dipole_152 engine |
| dipole_dissociation | ccsd, dft, obdh | inputs/dissociation_inputs.json; references/dissociation_reference.json |
| rs_obdh_test | obdh, lc_obdh, rs_obdh, ccsd_t | [He₂⁺, OH, and FH stretch curves](benchmarks/rs_obdh_test/README.md) with a calculated CCSD(T) reference |
| sie4x4 | dft, obdh; ORCA scripts under tools and jobs/orca | inputs/input.json; ORCA inputs generated per run |
| mipc | mp2, obmp2, obdh, b2plyp, pbe0 | Geometries remain in the existing method scripts; extracting them is a separate code change |
| aldehyde_cl | mp2, obdh | inputs/aldehyde.xyz and the existing geometry variants |
| hexanol_cl | mp2, obdh | inputs/input.xyz |
| torsional_pes | mp2, obdh | inputs/scan.json, ethanol.xyz, 1_butanol.xyz; results/torsional_pes/validation/ legacy PES |
| retinal | obmp2 | Existing scripts only |
| dimmer_cl | obmp2 (also METHOD=mp2), ccsdt | inputs/aad.json; CP dimer scan, shared MP2 embedding |

The obdh dipole driver already supports UHF, UMP2, OBMP2 and OBDH through method selection. Keep one driver instead of copying it into four folders. Method folder names describe existing drivers, not separate copies for every supported method.

## Folder rules

- benchmarks/<benchmark>/inputs/: one shared copy of identical geometry data.
- benchmarks/<benchmark>/references/: shared reference values.
- benchmarks/<benchmark>/methods/<method>/: calculation scripts; local helper imports stay beside their callers.
- benchmarks/<benchmark>/jobs/<method>/: submission and merge scripts.
- benchmarks/<benchmark>/tools/: input generators and collectors.
- shared/: one implementation of common helper modules. MP2 embedding callers use sys.path.insert with the repository-relative shared directory; do not copy mp2_embed.py into benchmarks.
- results/<benchmark>/<method>/legacy/: existing result workbooks. Keep their names to preserve their history.
- experiments/: exploratory scripts without an established benchmark.
- archive/: earlier launchers and input variants; excluded from the main benchmark navigation.

Use results/<benchmark>/<method>/<run_id>/ for future outputs. Use one results folder per run instead of overwriting a folder called final.

Do not create a new calculation script when only basis, coefficients, method selection or active region changes. Store those choices in a run configuration when the driver supports it. If it currently hard-codes a choice, changing that interface is a separate task.

## What moved

FILE_MAP.csv records original file locations and consolidation. SIE ORCA input entries now point to runtime generation instead of checked-in derived files. Identical copies were consolidated; differing input variants and result versions were preserved. ORCA generated inputs remain under their benchmark, with one generator and the two distinct collector versions given distinct names.

Earlier dipole geometries remain under archive/dipole_152/earlier_inputs rather than being silently substituted for the benchmark inputs. No scientific choice between different geometries was made.

## Running benchmark-layout-v1

Install pyCMF-v1 into the existing HPC environment at `/home/giahuy/.venv`.
The launcher uses this path by default. Set `PYCMF_V1_VENV` only when selecting
a different environment. Both pyCMF versions install the `pycmf` package, so the
editable installation replaces the version installed in this environment.
The validation below used pyCMF-v1 commit
`8d4ed33438d8264a01543cd35e27dce6ba410c4a` and PySCF 2.15.1.

Clone the developer checkout once, then install it in editable mode:

```bash
git clone https://github.com/QuantumLab-HCMUS/pyCMF-v1.git "$HOME/Code/pyCMF-v1"
env -u PYTHONPATH "$HOME/.venv/bin/python" -m pip install --no-deps -e "$HOME/Code/pyCMF-v1"
env -u PYTHONPATH "$HOME/.venv/bin/python" -c 'import pycmf, pyscf; print(pycmf.__file__, pyscf.__version__)'
```

From the job_HPC checkout, export `CODE_ROOT="$PWD"` before submitting. Default
calculation outputs go under `/data/giahuy/Result/benchmark-layout-v1/`, with the
same method and benchmark subpaths. Start fresh runs when changing backend.
The aldehyde MP2 launcher still targets the legacy 3.0R0 geometry, which was
not checked into the repository. Set `ALDEHYDE_XYZ` to the intended geometry
when using that launcher. Override charge and spin on its CLI if needed.

The OB adapters preserve the previous occupied–virtual convergence threshold,
the functional used by both sides of embedded OBDH, and the fitting basis of the
internal UKS reference in molecular OBDH. Molecular OBMP2 reporting retains the
old benchmark convention of rebuilding the HF energy with the OB fitting
basis on the final determinant. The v1 solver provides the orbitals and
correlation term. Dipole drivers preserve determinant, T2, scaled T2 and field
estimators. SIE scaling keeps the DFT one-shot seed and primary/diagnostic
selection rules. Its iteration history now reports the v1 commutator residual.

`shared/mp2_embed.py` and `shared/dft_embedding.py` use v1 SPADE and CL while
retaining PySCF's one-shot UMP2. Standalone reference methods still use PySCF.
Archive and experiment directories are outside the benchmark migration.

### Running a benchmark on a personal computer

In VS Code, select the pyCMF-v1 environment with **Python: Select Interpreter**.
Open a benchmark's `input_local.py`, edit the settings at the top and choose
**Run Python File**. For example, from the repository root in a terminal:

```bash
python benchmarks/dipole_cccbdb/input_local.py
python benchmarks/dipole_cccbdb/input_local.py --profile job --dry-run
```

Both profiles run the existing benchmark drivers with the selected interpreter.
`PROFILE = "quick"` is the default and runs the small case in the table.
`PROFILE = "job"` uses the selected job's scientific defaults and the local
`THREADS` and `MAX_MEMORY_MB`. Use the settings in each file (for example,
`MOLECULES`, `ALPHA_PAIRS`, `ACTIVE_COUNTS` or `DISTANCES`) to select the
cases. In particular, an SIE scaling run uses the listed alpha pairs instead
of submitting all 81 tasks. Its job profile runs the usual scaling summary.

| Local input | Default quick case | Job selections |
| --- | --- | --- |
| [aldehyde_cl](benchmarks/aldehyde_cl/input_local.py) | Neutral aldehyde, OBDH, 3 active atoms, No CL and CL1 | MP2/OBDH, geometry, charge, spin, active region, shells |
| [hexanol_cl](benchmarks/hexanol_cl/input_local.py) | OBDH, 2 active atoms, No CL and CL1 | MP2/OBDH, active region, shells |
| [dimmer_cl](benchmarks/dimmer_cl/input_local.py) | OBMP2, AA, R/R0 = 1, counterpoise | MP2/OBMP2/CCSD(T), R/R0 grid |
| [dipole_152](benchmarks/dipole_152/input_local.py) | AlH₂, OB job family | SP/NSP, CCSD/DFT/OB job family, molecules, estimator |
| [dipole_cccbdb](benchmarks/dipole_cccbdb/input_local.py) | HF, OB job family | CCSD/DFT/OB job family, molecules, estimator |
| [dipole_dissociation](benchmarks/dipole_dissociation/input_local.py) | FH at 0.75 and 1.00 Å, OB job family | CCSD/DFT/OB job family, systems, distances |
| [rs_obdh_test](benchmarks/rs_obdh_test/input_local.py) | He₂⁺ at 1.08 and 3.00 Å, 6-31G | He₂⁺, OH, or FH, distances, OBDH parameters |
| [torsional_pes](benchmarks/torsional_pes/input_local.py) | Ethanol, OBDH, CL1, 0°, 60°, 180° | MP2/OBDH, molecules, angles, shells |
| [sie4x4](benchmarks/sie4x4/input_local.py) | Scaling v2, He₂⁺ at R/R0 = 1, alpha (0.5, 0.4), 6-31G | Scaling v2, DFT job, scaling v1 or standard, systems, points, alpha pairs |
| [mipc](benchmarks/mipc/input_local.py) | MP2 complex driver, DFT grid level 0 | MP2/OBMP2/OBDH/PBE0/B2PLYP, complex/cation/ligands |
| [retinal](benchmarks/retinal/input_local.py) | Embedded OBMP2, DFT grid level 0 | Existing OBMP2 driver and geometry |

The other quick cases use STO-3G. The aldehyde MP2 job profile requires the
3.0R0 geometry, so set `XYZ` to the user's copy of that file. The large job
bases require enough local memory and disk space. `MAX_MEMORY_MB` is PySCF's
memory hint. The SIE4×4 entry uses the Python benchmark drivers.

Each run writes to a fresh `results/<benchmark>/local/<timestamp>/` directory.
The driver command and its output are echoed to the terminal and recorded in
`local.log`. Driver-generated per-point logs, checkpoints and result tables
stay in the same run directory. Use `--output-dir` to select another new
directory. Logs and outputs from the default local path are ignored by Git.

### Density and dipole from embedded OB solutions

Use [shared/embedded_properties.py](shared/embedded_properties.py) after the
embedded OBMP2 or OBDH solver has converged. It builds the two spin densities
separately in the AO basis, including when CL leaves unequal MO counts.

```python
# From the repository root. In a driver that already adds shared/ to sys.path,
# import make_rdm1_ao and dipole directly from embedded_properties.
from shared.embedded_properties import dipole, make_rdm1_ao

dm_ab = make_rdm1_ao(calc)
mu_det = dipole(calc)
mu_t2 = dipole(calc, t2_scale=1.0)
mu_scaled = dipole(calc, t2_scale=0.40)  # example OBDH input with a_c = 0.40
```

`make_rdm1_ao` returns the alpha and beta AO matrices. It includes the frozen
environment by default. Use `with_env=False` for the active density in the same
AO basis. `dipole` returns the signed Cartesian vector for the full system in
Debye. For charged systems, use the same `origin` (Bohr) when comparing dipoles.
The module uses the retained environment and T2 data of the pinned v1 solver.

Run the benchmark tests with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q --import-mode=importlib benchmarks
```

### Small-basis comparison

The baseline was `workspace/benchmark-layout` at `4dce97d`, using
pyCMF `bghuy_obdh_embed` at `04ece32`. Both checkouts used PySCF 2.15.1.
The cases below use STO-3G except where stated. Dipole differences are norms
of the differences between the signed Cartesian vectors.

| Benchmark | Compared case | Largest absolute difference |
| --- | --- | --- |
| aldehyde_cl | Neutral aldehyde, first active region, No CL and CL1 | MP2: 0; OBDH: 4.06e-10 Eh |
| hexanol_cl | First active region, No CL and CL1 | MP2: 0; OBDH: 7.63e-11 Eh |
| dimmer_cl | AA dimer, R/R0 = 1, counterpoise interaction energy | MP2: 0; OBMP2: 1.02e-6 kcal/mol |
| torsional_pes | Ethanol, CL1, 0°, 60°, 180° | MP2: 0; OBDH: 4.59e-11 Eh |
| sie4x4 | He₂⁺, 6-31G, standard and scaling v2 at R/R0 = 1 and DL | 8.46e-10 Eh for valid OB pairs |
| dipole_cccbdb | HF, seven density estimators and four finite-field estimators | Density: 4.80e-9 D; field: 1.94e-5 D |
| dipole_152 | AlH₂ doublet, seven density estimators and four finite-field estimators | Density: 7.29e-7 D; field: 9.83e-5 D |
| dipole_dissociation | FH, 0.75 and 1.00 Å, eight methods | 7.23e-10 D in the bond-axis component |
| mipc | Complex, MP2 and B2PLYP. PBE0, OBMP2 and OBDH used DFT grid level 0 | MP2, B2PLYP, PBE0: 0; OBMP2 and OBDH: at most 1.14e-10 Eh |
| retinal | Existing geometry, embedded OBMP2, DFT grid level 0 | 4.71e-10 Eh |

At He₂⁺ DL the UHF-seeded scaling-v2 run reached 300 cycles on both sides
without converging. Its last iterates were excluded from the maximum. The legacy
STO-3G OB solvers also failed when a spin channel had no virtual orbitals, so the
He₂⁺ comparison uses 6-31G.

The molecular dipole runs use the non-embedded property path. In a separate
open-shell OH···He check (6-31G), both embedded OB methods converged with CL1.
CL1 retained seven virtuals in each spin channel and the total MO counts were
12 and 11. In the pinned v1, `_channels()` then raised `ValueError` when packing
these unequal occupation arrays for `make_rdm1()` and `dip_moment()`. Both
properties returned successfully with CL disabled. The shared property module
handles the unequal MO counts and reproduces the native results with CL disabled.
The embedding calculations in the table compare energies.

These are local representative runs. Production-basis grids and SLURM execution
are outside this comparison.
