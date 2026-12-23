# RS-OBDH bond-stretch benchmark

This benchmark compares OBDH, LC-OBDH and RS-OBDH with CCSD(T) on identical
geometries in the same basis. The aug-cc-pVTZ correlation audit spans the
He₂⁺ dissociation curve and the interaction curves of neutral He₂ and Ne₂.

| System | Charge, spin | Anchor (Å) | Purpose |
| --- | --- | --- | --- |
| He₂⁺ | +1, doublet | 1.08 | Revisit the localized and delocalized solutions seen in the LC-OBDH pilot |
| He₂ | 0, singlet | 3.00 | Resolve the dispersion well and long-distance tail |
| Ne₂ | 0, singlet | 3.10 | Check the dispersion curve with more electrons |
| OH | 0, doublet | 0.97 | Stress-test open-shell OBDH convergence as the O–H bond stretches |
| FH | 0, singlet | 0.917 | Use the bond from the existing dipole dissociation benchmark to probe spin breaking |

The selected distances are in `inputs/stretch_inputs.json`. All methods
use exact AO integrals in the same basis, with all electrons correlated.
Each geometry is initialized independently. Each method uses the same HF
input for a given seed and geometry. Neutral He₂ and Ne₂ use RHF and
Boys–Bernardi counterpoise at every distance, with each monomer in the
dimer's ghost basis. He₂⁺ uses separate symmetric and
localized beta-density seeds (`sym` and `loc`). These names label
the initial densities. The `population_A_hf` and `population_A_det`
columns show where the final solutions actually land. The ion curve extends
to 50 Å and uses the energy of the isolated integer-charge fragments
He + He⁺ as its asymptote. OH and FH use the existing
`shared/projection.py` UHF stability procedure after convergence.

| Method key | Exchange | DFA correlation | OBMP2 integrals |
| --- | --- | --- | --- |
| `obdh` | Global B88/HF | Scaled LYP | Full Coulomb |
| `lc_obdh` | Short-range ITYH/HF and full long-range HF exchange | Scaled LYP | Full Coulomb |
| `lc_obdh_lr_corr` | Same as LC-OBDH | Scaled LYP | Long-range Coulomb |
| `lc_obdh_sr_lyp` | Same as LC-OBDH | Scaled LYP plus short-range LYP | Full Coulomb |
| `rs_obdh` | Same exchange as LC-OBDH | Scaled LYP plus short-range LYP (`GGA_C_LYPR`) | Long-range Coulomb |

Default parameters are `a_x=0.53`, `a_c=0.27` and `omega=0.3` inverse bohr.
These are a B2PLYP-derived starting pair and a trial range parameter. The
two intermediate variants isolate the effects of changing the OBMP2
integrals and adding the short-range DFA term while holding exchange fixed.
The correlation kernel in these variants changes the ERIs used in the
amplitudes and amplitude-linear BCH contractions. The BCH HF Fock remains
full Coulomb, and the SCF updates the orbital energies with the OBDH Fock.
The CCSD(T) job computes CCSD and the perturbative triples correction
from the same HF reference. The deepest stretches can challenge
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

The first command runs He₂⁺ at 1.08 and 3.00 Å. The job profile runs the
full He₂⁺, He₂ and Ne₂ grids. Both profiles use aug-cc-pVTZ. Local output follows
`results/rs_obdh_test/local/<timestamp>/`, including a temporary PySCF
directory managed by `shared/local_run.py`.

## HPC launch and merge

Run from the job_HPC checkout. The job scripts follow the
`dipole_cccbdb` layout, with the same code root, virtual environment and
/data result conventions. The array order is `0=He2_plus`, `1=OH`, `2=FH`,
`3=He2`, `4=Ne2`. Each task runs one full curve. The default array is `0-2%2`.
Select `ARRAY_SPEC=0,3,4%2` for the correlation audit.

`^bash
cd /home/giahuy/Code/job
ARRAY_SPEC=0,3,4%2 bash benchmarks/rs_obdh_test/jobs/ccsdt/job.sh --submit
ARRAY_SPEC=0,3,4%2 bash benchmarks/rs_obdh_test/jobs/obdh/job.sh --submit
`^

Both methods default to aug-cc-pVTZ. Set `BASIS` identically for both jobs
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
- `interaction_kcal_mol` is the dimer energy minus the sum of the two
  fragment energies. It is counterpoise-corrected for neutral dimers and
  measured from He + He⁺ for the ion. `interaction_error_kcal_mol` compares
  this quantity to CCSD(T).
- `e_ob_corr_initial_Eh` records the scaled OBMP2 contribution at the input
  HF orbitals. `e_ks_initial_Eh` is the DFA reference at the same orbitals.
- Failed or missing energies have an explicit status and no calculated error.
  Both the point and anchor must converge to report a relative-energy error.
  For He₂⁺, check the reported populations before interpreting a
  seed-matched comparison. A seed can converge to different solutions under
  different methods.

## SR-PBE / long-range correlation scan

`methods/obdh/scan_RS_correlation.py` is an opt-in neutral-dimer
experiment. It leaves the default OBDH/LC/RS calculations unchanged.
It uses the same 10 distances per dimer and aug-cc-pVTZ basis, exact
integrals, all electrons, grid 4, and CP monomer energies at each
distance. For these identical spin-singlet fragments, one ghost
monomer is doubled; `--reflect` computes both explicitly and asserts
agreement. RKS and OB energy/gradient thresholds are respectively
`1e-12/1e-7` and `1e-11/1e-7`.

- `mix_ityh_w0.3_a0.27`: previous RS-OBDH with B88-derived SR exchange.
- `mix_pbe_*`: replace only the SR DFT exchange by
  `GGA_X_PBE_ERF_GWS` (retain 0.53 SR-HF, 1.0 LR-HF,
  0.73 LYP + 0.27 SR-LYP). Scan omega 0.2–0.6 at ac=0.27 and
  ac=0.27, 0.50, 0.75, 1 at omega=0.3. The LYP weights are
  **fixed**, so this is an isolation test, not a balanced functional fit.
- `rsh_pbe_*`: 100% LR-HF + SR-PBE exchange and SR-PBE correlation
  (`GGA_C_PBE_ERF_GWS`), no full-range LYP, 100% LR-MP2 or
  LR-OBMP2, at omega=0.3 and 0.5. Both start from the same
  self-consistent RSH orbitals. The MP2 control asserts that the
  existing BCH1 energy agrees with independent PySCF LR-MP2.
- `*_ob_rsh_fock` (opt-in diagnostic): also replace the full-HF
  Fock in the quadratic BCH term with the current RSH Fock.
  The initial BCH2 energy is checked against LR-MP2 on canonical
  RSH orbitals. This is a restricted, experimental control in the
  benchmark, not a change to the pyCMF library.

`--cache-eri` caches exact AO integrals for RKS J/K; no density fitting.
Use a new output directory for different scientific settings. Point
CSVs include the dimer and fragment total, reference and correlation
energies, their CP differences, and convergence flags.

Local (from the job repository, with the pyCMF-v1 environment active):

```bash
D=benchmarks/rs_obdh_test/methods/obdh/scan_RS_correlation.py
OUT=results/rs_obdh_test/local/corr_scan
python "$D" --system He2 --outdir "$OUT" --diagnostic --cache-eri
python "$D" --system Ne2 --outdir "$OUT" --diagnostic --cache-eri
python "$D" --outdir "$OUT" --merge
```

HPC (same paths, environment and temporary directory as the original job):

```bash
RS_CORR_SCAN=1 bash benchmarks/rs_obdh_test/jobs/obdh/job.sh --submit
# After completion; use the existing CCSD(T) curve.csv of the same basis.
RS_CORR_SCAN=1 OUTPUT_DIR="$OB_DIR" bash benchmarks/rs_obdh_test/jobs/obdh/job.sh --merge --ref-dir "$CC_DIR"
```

The opt-in job defaults to array 3–4 (He2, Ne2) and includes the
RSH-Fock diagnostic. The merge writes `scan.csv`, pairing any provided
CCSD(T) data by system, distance and basis.

For an additional compressed-geometry control, keep omega=0.3 and
ac=1, initialize all four calculations from HF and cross the mixed/pure
RSH exchange with mixed LYP/SR-PBE correlation. This isolates exchange
and correlation choices without changing the OB solver:

```bash
python "$D" --system He2 --distances 2.5 --outdir "${OUT}_partition" --cache-eri \
    --methods mix_x_lyp_c mix_x_sr_pbe_c rsh_x_lyp_c rsh_x_sr_pbe_c
python "$D" --system Ne2 --distances 2.6 --outdir "${OUT}_partition" --cache-eri \
    --methods mix_x_lyp_c mix_x_sr_pbe_c rsh_x_lyp_c rsh_x_sr_pbe_c
```

## Method hierarchy (neutral dimers)

Use `methods/obdh/bench_RS_hierarchy.py` to compare standard full-range
WFT/DFT, independent range-separated methods, matched perturbative double
hybrids, and the OBDH variants at the same basis and CP geometry grid.
The two deliberately uncompensated diagnostics are distinguished:
`lr_hf_hamiltonian` applies erf(0.5 r)/r to LR J and K (different
Hamiltonian; not a full-Coulomb energy approximation);
`lr_xhf` keeps full Hartree and LR exchange only, with no short-range
DFA complement. The latter can also be followed by LR-MP2.

The physical-Hamiltonian comparisons include full-range HF, MP2,
OBMP2, HF+dRPA; PBE, BLYP, PBE0, HSE06, LC-wPBE, CAM-B3LYP, wB97X;
the B2PLYP and matched LC/RS-DH controls; pure RSH-PBE (omega 0.3,
0.5) and RSH-LDA (omega 0.5) with LR-MP2 and LR direct RPA.
PBE-QIDH and the GWS-based RSX-QIDH model use the published QIDH
coefficients (the latter is not claimed to be identical to Gaussian's
implementation). No empirical dispersion correction is added.

The independent LR-dRPA uses the exact closed-shell singlet trace
formula; the full-range and LR implementations were validated against
independent imaginary-frequency ACFD quadrature. RSH+LR-CCSD(T) uses the
same canonical RSH orbitals, Fock, and LR residual interaction at
omega=0.5, keeping the short-range density functional at the RSH reference
density. An assertion checks the canonical Fock and the initial MP2
correlation against PySCF LR-MP2 before the CC iterations.

The two fixed-orbital BCH2 controls share identical RSH orbitals,
orbital energies and LR amplitudes, but differ in the HF vs RSH Fock
used in the BCH contractions. The experimental RSH-Fock OB solver
remains in this benchmark, not in the library core.

Local (from job_HPC):

```bash
D=benchmarks/rs_obdh_test/methods/obdh/bench_RS_hierarchy.py
OUT=results/rs_obdh_test/local/rs_hierarchy
python "$D" --system He2 --outdir "$OUT" --threads 4
python "$D" --system Ne2 --outdir "$OUT" --threads 4
python "$D" --outdir "$OUT" --merge
```

Use `--controls-only` to omit the old OB/CC curves and the advanced
LR-CC and BCH controls; choose `--methods` for selected cases in a
separate output directory. Default runs use all methods, without fitting
to the CCSD(T) values. Exact integral caching is used for RKS J/K.
Both monomers are symmetry-equivalent; `--reflect` computes and checks
each explicitly. The merged file is `hierarchy.csv`.

HPC (same existing code root, venv, result and scratch paths):

```bash
RS_HIERARCHY=1 bash benchmarks/rs_obdh_test/jobs/obdh/job.sh --submit
RS_HIERARCHY=1 OUTPUT_DIR=".../completed_job_id" bash benchmarks/rs_obdh_test/jobs/obdh/job.sh --merge
```

Default array 3–4 (He2 and Ne2), aug-cc-pVTZ. The other job modes and
old path conventions are unchanged. This hierarchy is a neutral-dimer
dispersion test, not a benchmark of ionic or covalent dissociation.
