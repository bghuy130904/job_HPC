# RS-OBDH bond-stretch benchmark

This benchmark compares OBDH, LC-OBDH and RS-OBDH with a UHF-based CCSD(T)
reference on identical geometries in the same basis.

| System | Charge, spin | Anchor (Å) | Purpose |
| --- | --- | --- | --- |
| He₂⁺ | +1, doublet | 1.08 | Revisit the localized and delocalized solutions seen in the LC-OBDH pilot |
| OH | 0, doublet | 0.97 | Stress-test open-shell OBDH convergence as the O–H bond stretches |
| FH | 0, singlet | 0.917 | Use the bond from the existing dipole dissociation benchmark to probe spin breaking |

The selected distances are in `inputs/stretch_inputs.json`. All methods
use exact AO integrals in the same basis, with all electrons correlated.
Each geometry is initialized independently. Each method uses the same UHF
input for a given seed and geometry. He₂⁺ uses separate symmetric and
localized beta-density seeds (`sym` and `loc`). These names label
the initial densities. The `population_A_hf` and `population_A_det`
columns show where the final solutions actually land. OH and FH use the
existing `shared/projection.py` UHF stability procedure after convergence.

| Method key | Exchange | DFA correlation | OBMP2 integrals |
| --- | --- | --- | --- |
| `obdh` | Global B88/HF | Scaled LYP | Full Coulomb |
| `lc_obdh` | Short-range ITYH/HF and full long-range HF exchange | Scaled LYP | Full Coulomb |
| `rs_obdh` | Same exchange as LC-OBDH | Scaled LYP plus short-range LYP (`GGA_C_LYPR`) | Long-range Coulomb |

Default parameters are `a_x=0.53`, `a_c=0.27` and `omega=0.3` inverse bohr.
These are a B2PLYP-derived starting pair and a trial range parameter.
The CCSD(T) job computes CCSD and the perturbative triples correction
from the same UHF reference. The deepest stretches can challenge
single-reference CCSD(T) even when CCSD converges. Check the saved UHF
spin, branch population and triples correction before interpreting those
points. See [Taube and Bartlett, J. Chem. Phys. 128, 044110](https://doi.org/10.1063/1.2830236).

## Local runs

Use the Python environment with the RS-OBDH branch of pyCMF-v1 installed.
Edit `SYSTEMS`, `DISTANCES`, `METHODS`, `ALPHA` and `OMEGA` at the
top of `input_local.py` when selecting a subset. Each method in the run
uses the same driver as on Slurm.

`^bash
python benchmarks/rs_obdh_test/input_local.py
python benchmarks/rs_obdh_test/input_local.py --profile job --dry-run
python benchmarks/rs_obdh_test/input_local.py --profile job
`^

The first command runs He₂⁺ at 1.08 and 3.00 Å in 6-31G. The job profile uses
the full input grid and aug-cc-pVDZ. Local output follows
`results/rs_obdh_test/local/<timestamp>/`, including a temporary PySCF
directory managed by `shared/local_run.py`.

## HPC launch and merge

Run from the job_HPC checkout. The job scripts follow the
`dipole_cccbdb` layout, with the same code root, virtual environment and
/data result conventions. The array order is `0=He2_plus`, `1=OH`,
`2=FH`. Each task runs one full curve. For example,
`ARRAY_SPEC=0` submits only He₂⁺.

`^bash
cd /home/giahuy/Code/job
bash benchmarks/rs_obdh_test/jobs/ccsdt/job.sh --submit
bash benchmarks/rs_obdh_test/jobs/obdh/job.sh --submit
`^

Both methods default to aug-cc-pVDZ. Set `BASIS` identically for both jobs
when changing it. The OBDH job reads `ALPHA_X`, `ALPHA_C` and `OMEGA`
from the environment. Both launchers load `python3.9` and activate
`/home/giahuy/.venv`, with the existing `PYCMF_V1_VENV` override.
The jobs export `TMPDIR` and `PYSCF_TMPDIR` under
`/data/giahuy/pyscf_tmp/rs_obdh_test/<job>/<task>/`. The per-attempt scratch
folder is removed on exit. Set `KEEP_TMP=1` to retain it.

After both arrays finish, use the two IDs printed by `sbatch`.

`^bash
CC_ID=12345
OB_ID=12346
CC_DIR="/data/giahuy/Result/benchmark-layout-v1/CCSD/rs_obdh_test/$CC_ID"
OB_DIR="/data/giahuy/Result/benchmark-layout-v1/OBDH/rs_obdh_test/$OB_ID"

OUTPUT_DIR="$CC_DIR" bash benchmarks/rs_obdh_test/jobs/ccsdt/job.sh --merge
OUTPUT_DIR="$OB_DIR" bash benchmarks/rs_obdh_test/jobs/obdh/job.sh --merge --ref-dir "$CC_DIR"
`^

## Outputs

The driver writes `curve_<system>.meta.json`, per-geometry logs under
`logs/` and a `curve.csv` when merged. Slurm also writes `curve_<system>.txt`
and `_output`/`_error` logs in the established result hierarchy. Rerunning
with the same output directory and scientific settings skips successful rows
and retries incomplete rows. A changed setup requires a new output directory.

- `point_error_kcal_mol` is the total energy difference to CCSD(T) at the
  same geometry, basis and starting seed.
- `deltaE_error_kcal_mol` compares curve shapes after subtracting each
  method's own energy at the specified anchor `r0_A`.
- Failed or missing energies have an explicit status and no calculated error.
  Both the point and anchor must converge to report a relative-energy error.
  For He₂⁺, check the reported populations before interpreting a
  seed-matched comparison. A seed can converge to different solutions under
  different methods.
