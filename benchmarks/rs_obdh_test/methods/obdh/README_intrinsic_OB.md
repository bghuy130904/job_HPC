# Intrinsic OB research controls (no active CI correction)
This stage keeps the canonical-transformation/one-body Hamiltonian and tests
parameter-free stationary amplitudes, BW-s2-inspired amplitude equations with
alpha=1, and a kappa=1.45 Eh^-1 amplitude-damping control. The two BW controls
differ in whether BCH2 contains the repartitioned occupied Fock or the original
reference Fock. Neither is a published BW-OB functional. The kappa control is
not kappa-OOMP2; the code rejects nonpositive excitation gaps.

The unmodified RSDH-OB prototype is the primary dispersion candidate: the
Kalai–Toulouse partition (omega=.46, lambda=.58) is retained, including mixed
integrals and short-range density-functional complement. No CI term is included
in any method energy. FCI is an exact-in-basis reference only (CCSD(T) for CP).
The prior active-space files are historical diagnostics, excluded from this
direction. The OBMP2+W and OBLCCD controls use the existing full-Coulomb OBMP2
implementations; their W terms are not silently enabled in OBDH.

Use the existing pyCMF environment and paths. From job_HPC:
```bash
D=benchmarks/rs_obdh_test/methods/obdh
OUT=results/rs_obdh_test/local/intrinsic
python "$D/validate_intrinsic_ob.py"
python "$D/intrinsic_reference.py" H2 5 --basis cc-pvtz --out "$OUT/ref"
python "$D/bench_intrinsic_ob.py" H2 5 --basis cc-pvtz --out "$OUT" --methods ccsd_t,dh,obdh,oodh,obmp2,full_bw,full_bw_original,rsdh_mp2,rsdh_ob,rsdh_stationary,rsdh_bw,rsdh_bw_original
python "$D/bench_ob_w_control.py" H2 5 --out "$OUT/w"
python "$D/bench_intrinsic_ob.py" HeNe 3.2 --out "$OUT" --methods ccsd_t,mp2,obmp2,dh,oodh,obdh,rsdh_mp2,rsdh_ob,rsdh_stationary,rsdh_bw,rsdh_bw_original,rsdh_kappa
```

The CP benchmark uses aug-cc-pVTZ unless overridden; for unlike fragments
both ghost-fragment energies are computed independently. The OO-DH comparator
is pyCMF's experimental unrestricted OODH from a converged hybrid seed, not a
restricted OODH implementation. OBMP2/OBDH start from HF; RSDH methods start
from their hybrid reference. Retain spin diagnostics and all failures; do not
interpret a broken-spin energy as a spin-pure solution. No job script, original
path, or core pyCMF solver is changed. Drivers are local/HPC-callable Python,
not new SLURM jobs.

References: Kalai and Toulouse, JCP 148, 164105 (2018),
DOI 10.1063/1.5025561; Carter-Fenk and Head-Gordon, JCP 158, 234108 (2023),
DOI 10.1063/5.0150033; Lee and Head-Gordon, arXiv:1807.06185.
