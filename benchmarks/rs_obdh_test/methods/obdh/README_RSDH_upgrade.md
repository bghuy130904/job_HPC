# Two-parameter RSDH-OB research pilot (not production OBDH)
Kalai–Toulouse JCP 148, 164105 (2018), DOI 10.1063/1.5025561,
approximation 3, using LibXC GWS SR-PBE and published omega=0.46,
lambda=0.58. Exact mixed operator w_lr + lambda*w_sr in both amplitude
and BCH integral contractions; current hybrid Fock in BCH; complementary
correlation E_c^sr(omega) - lambda^2 E_c^sr(omega/sqrt(lambda)).
This extends the published perturbative functional experimentally to OB;
it is not a derivation of the correlated-density functional response.

The restricted and unrestricted H2 pilots compare with FCI in aug-cc-pVTZ;
H2+ is a one-electron SIE check. He2, Ne2 and parallel (H2)2 are CP tests;
for He2/Ne2 old reference data are reused in the analysis, H2 dimer has
new CCSD(T). CP fragments identical by symmetry, one ghost fragment doubled.
No parameter fit and no change to existing production jobs or paths.

From job_HPC with the existing pyCMF RS environment active:
```bash
D=benchmarks/rs_obdh_test/methods/obdh
OUT=results/rs_obdh_test/local/rs_upgrade
python "$D/validate.py"
python "$D/bench_upgrade.py" --system H2 --r 3 --out "$OUT" --threads 4
python "$D/bench_upgrade.py" --system H2 --r 3 --unrestricted --out "$OUT" --threads 4
python "$D/bench_upgrade.py" --system H2dimer --r 3.5 --out "$OUT" --threads 4 --methods hf,mp2,obmp2,obdh,lc_obdh,rs_obdh,rsh,rsdh,ccsd_t
python "$D/ob_active_control.py" --out "$OUT" --threads 4
python "$D/active_control.py" --out "$OUT" --threads 4
```

The active controls are H2-only, fixed-density/fixed-orbital research
diagnostics. The valence virtual is chosen by projection onto the
antisymmetric minimal H 1s pair; the OB control masks its double amplitude,
recomputes BCH correlation with all other amplitudes fixed, then adds the
2e2o CI correction. No active-space orbital/density relaxation, no general
multireference solver, no assertion of size consistency. Not a library
patch or an HPC job submission. Read the full analysis before extrapolating
to general molecules.
