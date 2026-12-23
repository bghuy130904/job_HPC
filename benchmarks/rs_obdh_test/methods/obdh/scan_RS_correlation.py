"""Neutral-dimer CP scan: isolate SR exchange, LR correlation and OB feedback."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import pycmf
from pyscf import dft, gto, lib, mp, scf, __version__ as pyscf_version
from pycmf.mol.obdh import ROBDH

from calc_OBDH_standard import KCAL_PER_HARTREE

INPUT = Path(__file__).resolve().parents[2] / "inputs" / "stretch_inputs.json"


def variants():
    # Hold all LYP terms fixed during the coefficient scan.
    c = "0.73*LYP + 0.27*GGA_C_LYPR"
    for w in (.2, .3, .4, .5, .6):
        x = f"0.53*SR_HF({w}) + LR_HF({w}) + 0.47*GGA_X_PBE_ERF_GWS"
        for a in ((.27, .5, .75, 1.) if w == .3 else (.27,)):
            yield f"mix_pbe_w{w:g}_a{a:g}", f"{x}, {c}", w, a, "ob"
    yield "mix_ityh_w0.3_a0.27", "0.53*SR_HF(0.3) + LR_HF(0.3) + 0.47*ITYH, " + c, .3, .27, "ob"
    # Pure RSH partition: no global full-range DFA correlation.
    for w in (.3, .5):
        xc = f"LR_HF({w}) + GGA_X_PBE_ERF_GWS, GGA_C_PBE_ERF_GWS"
        for kind in ("mp2", "ob"):
            yield f"rsh_pbe_w{w:g}_{kind}", xc, w, 1., kind


def diagnostic_variants():
    # Experimental control, not the production OBDH method.
    for w in (.3, .5):
        xc = f"LR_HF({w}) + GGA_X_PBE_ERF_GWS, GGA_C_PBE_ERF_GWS"
        yield f"rsh_pbe_w{w:g}_ob_rsh_fock", xc, w, 1., "ob_rsh_fock"


def partition_variants():
    # Factorial isolation of the reference exchange/correlation choices.
    # Use HF initialization in all four cases and keep ac=1, omega=0.3.
    for xn, x in (
        ("mix_x", "0.53*SR_HF(0.3) + LR_HF(0.3) + 0.47*GGA_X_PBE_ERF_GWS"),
        ("rsh_x", "LR_HF(0.3) + GGA_X_PBE_ERF_GWS"),
    ):
        for cn, c in (("lyp_c", "0.73*LYP + 0.27*GGA_C_LYPR"),
                      ("sr_pbe_c", "GGA_C_PBE_ERF_GWS")):
            yield f"{xn}_{cn}", f"{x}, {c}", .3, 1., "ob"


class RSHFockOBDH(ROBDH):
    """Use the current RSH Fock in the quadratic BCH term as a diagnostic."""

    def get_hf(self):
        return self._scf  # converged RKS object; build reevaluates at current DM

    def get_reference(self, dm, h1e, vhf, fock_hf, e_hf):
        # build() already evaluated RSH energy and Fock through RKS.
        return fock_hf, e_hf, self.ac


def scf_run(mf, dm=None):
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-7, 200
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError("Reference SCF did not converge")
    return mf


def lr_mp2(ks, w):
    lr = ks.copy()
    lr.mol = ks.mol.copy()
    lr.mol.set_range_coulomb(w)
    lr._eri = None
    return float(mp.MP2(lr).kernel(with_t2=False)[0])


def cache_ks_jk(ks, cache):
    """Optional exact integral cache; no density fitting or cutoff change."""
    def get_jk(mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        w = float(omega or 0.)
        if w not in cache:
            with ks.mol.with_range_coulomb(w):
                cache[w] = ks.mol.intor("int2e", aosym="s8")
        return scf.hf.dot_eri_dm(cache[w], dm, hermi, with_j, with_k)

    ks.get_jk = get_jk
    ks.direct_scf = False


def energy(mf, case, args, refs, cache):
    name, xc, w, a, kind = case
    seed = mf
    if name.startswith("rsh_"):
        if xc not in refs:
            ks = dft.RKS(mf.mol, xc=xc)
            ks.grids.level = args.grid
            if args.cache_eri:
                cache_ks_jk(ks, cache)
            refs[xc] = scf_run(ks, mf.make_rdm1())
        seed = refs[xc]
        if kind == "mp2":
            ec = lr_mp2(seed, w)
            # BCH1 should reproduce ordinary lrMP2 at the same RSH orbitals.
            check = pycmf.OBDH(seed, xc=xc, ac=a, omega_corr=w,
                               grids_level=args.grid, bch_order=1)
            initial = check.build(*check._init_orbitals())
            np.testing.assert_allclose(initial.e_corr, ec, rtol=0, atol=1e-10)
            np.testing.assert_allclose(initial.e_ref, seed.e_tot, rtol=0, atol=1e-9)
            return float(seed.e_tot + ec), float(seed.e_tot), ec, True
    options = dict(xc=xc, ac=a, omega_corr=w, grids_level=args.grid,
                   max_cycle=300, conv_tol=1e-11, conv_tol_grad=1e-7)
    if kind == "ob_rsh_fock":
        obj = RSHFockOBDH(seed).set(**options)
        initial = obj.build(*obj._init_orbitals())
        np.testing.assert_allclose(initial.e_corr, lr_mp2(seed, w),
                                   rtol=0, atol=1e-9)
        np.testing.assert_allclose(initial.e_ref, seed.e_tot, rtol=0, atol=1e-9)
    else:
        obj = pycmf.OBDH(seed, **options)
    # This uses the existing full-HF BCH Fock, not a new formal RSH BCH.
    obj.kernel()
    return float(obj.e_tot), float(obj.e_ref), float(obj.e_tot - obj.e_ref), bool(obj.converged)


def run_point(system, r, cases, args, reflect=False):
    atom = {"He2": "He", "Ne2": "Ne"}[system]
    energies = {}
    geometries = {"dimer": [(atom, (0, 0, 0)), (atom, (0, 0, r))],
                  "fragment": [(atom, (0, 0, 0)), ("ghost-" + atom, (0, 0, r))]}
    if reflect:
        geometries["mirror"] = [("ghost-" + atom, (0, 0, 0)), (atom, (0, 0, r))]
    for fragment, geometry in geometries.items():
        mol = gto.M(atom=geometry, basis=args.basis, max_memory=args.max_memory,
                    verbose=0)
        mf = scf_run(scf.RHF(mol))
        refs = {}
        cache = {0.: mf._eri} if mf._eri is not None else {}
        energies[fragment] = {}
        for case in cases:
            name = case[0]
            e = energy(mf, case, args, refs, cache)
            if not all(math.isfinite(x) for x in e[:3]):
                raise RuntimeError(f"Nonfinite energy: {system} {r} {name} {fragment}")
            energies[fragment][name] = e
            print(system, r, fragment, name, e[-1], flush=True)
    rows = []
    for name, xc, w, a, kind in cases:
        d, m = energies["dimer"][name], energies["fragment"][name]
        m2 = energies.get("mirror", energies["fragment"])[name]
        if reflect:
            np.testing.assert_allclose(m[:3], m2[:3], rtol=0, atol=1e-9,
                                       err_msg=f"CP reflection {system} {r} {name}")
        status = "ok" if d[-1] and m[-1] and m2[-1] else "not_converged"
        delta = [KCAL_PER_HARTREE * (d[i] - m[i] - m2[i]) for i in range(3)]
        rows.append(dict(system=system, r_A=r, basis=args.basis, grid=args.grid,
                         method=name, xc=xc, omega=w, ac=a, status=status,
                         e_dimer_Eh=d[0], e_fragments_Eh=m[0]+m2[0],
                         e_ref_dimer_Eh=d[1], e_ref_fragments_Eh=m[1]+m2[1],
                         e_corr_dimer_Eh=d[2], e_corr_fragments_Eh=m[2]+m2[2],
                         interaction_kcal_mol=delta[0] if status == "ok" else "",
                         reference_interaction_kcal_mol=delta[1] if status == "ok" else "",
                         correlation_interaction_kcal_mol=delta[2] if status == "ok" else "",
                         pyscf=pyscf_version, pycmf=pycmf.__version__,
                         libxc=dft.libxc.__version__, reflected=reflect, cache_eri=args.cache_eri))
    return rows


def merge(outdir, ref_dir):
    rows = []
    for path in sorted(outdir.glob("He2_*.csv")) + sorted(outdir.glob("Ne2_*.csv")):
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise SystemExit("No point CSV files found")
    refs = {}
    if ref_dir:
        with (ref_dir / "curve.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if (row["method"] == "ccsd_t" and row["status"] == "ok"
                        and row["fragment_status"] == "ok"
                        and row["interaction_kcal_mol"]):
                    refs[row["system"], float(row["r_A"]), row["basis"].lower()] = float(
                        row["interaction_kcal_mol"])
    keys = set()
    for row in rows:
        key = row["system"], float(row["r_A"]), row["basis"].lower()
        identity = (*key, row["method"])
        if identity in keys:
            raise SystemExit(f"Duplicate result: {identity}")
        keys.add(identity)
        ref = refs.get(key)
        row["ccsdt_interaction_kcal_mol"] = ref if ref is not None else ""
        row["interaction_error_kcal_mol"] = (
            float(row["interaction_kcal_mol"]) - ref
            if ref is not None and row["status"] == "ok" else "")
    with (outdir / "scan.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", choices=("He2", "Ne2"))
    p.add_argument("--distances", type=float, nargs="+")
    p.add_argument("--basis", default="aug-cc-pvtz")
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-memory", type=int, default=3000)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--ref-dir", type=Path)
    p.add_argument("--diagnostic", action="store_true",
                   help="Also evaluate experimental RSH-Fock BCH control")
    p.add_argument("--cache-eri", action="store_true", help="Cache exact AO ERIs for RKS J/K")
    p.add_argument("--reflect", action="store_true", help="Explicitly compute both CP monomers")
    p.add_argument("--methods", nargs="+", choices=[c[0] for c in (*variants(), *diagnostic_variants(), *partition_variants())])
    args = p.parse_args()
    if args.merge:
        merge(args.outdir, args.ref_dir)
        return
    if not args.system:
        p.error("--system is required unless --merge is used")
    lib.num_threads(args.threads)
    cases = ([c for c in (*variants(), *diagnostic_variants(), *partition_variants()) if c[0] in args.methods]
             if args.methods else list(variants()) + (list(diagnostic_variants()) if args.diagnostic else []))
    distances = args.distances or json.loads(INPUT.read_text())[args.system]["distances"]
    args.outdir.mkdir(parents=True, exist_ok=True)
    for r in distances:
        rows = run_point(args.system, r, cases, args, args.reflect)
        filename = args.outdir / f"{args.system}_{r:g}.csv"
        tmp = filename.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        os.replace(tmp, filename)


if __name__ == "__main__":
    main()
