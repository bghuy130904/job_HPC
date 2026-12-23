"""Independent neutral-dimer CP ladder: HF, DFT, MP2, dRPA, DH and OB methods."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import pycmf
from pyscf import ao2mo, cc, dft, gto, lib, mp, scf, __version__ as pyscf_version

from calc_OBDH_standard import KCAL_PER_HARTREE
from scan_RS_correlation import INPUT, RSHFockOBDH, cache_ks_jk, lr_mp2, scf_run

GLOBAL = "0.53*HF + 0.47*B88, 0.73*LYP"
LCX = "0.53*SR_HF(0.3) + LR_HF(0.3) + 0.47*ITYH"
LC = LCX + ", 0.73*LYP"
RS = LC + " + 0.27*GGA_C_LYPR"


def rsh(w, lda=False):
    x, c = ("LDA_X_ERF", "LDA_C_PW_ERF") if lda else ("GGA_X_PBE_ERF_GWS", "GGA_C_PBE_ERF_GWS")
    return f"LR_HF({w:g}) + {x}, {c}"


def methods():
    # key: (reference, perturbative/OB correction, omega_corr, weight)
    yield "hf", ("HF", "none", None, 0.)
    yield "mp2", ("HF", "mp2", None, 1.)
    yield "obmp2", ("HF", "ob", None, 1.)
    yield "hf_drpa", ("HF", "drpa", None, 1.)
    # These deliberately omit the SR complement; only the first changes J.
    yield "lr_hf_hamiltonian", ("LR_HF_HAMILTONIAN", "none", None, 0.)
    yield "lr_xhf", ("LR_HF(0.5),", "none", None, 0.)
    yield "lr_xhf_lrmp2", ("LR_HF(0.5),", "mp2", .5, 1.)
    for name, xc in (("pbe", "PBE"), ("blyp", "BLYP"), ("pbe0", "PBE0"),
                     ("hse06", "HSE06"), ("lc_wpbe", "LC_WPBE"),
                     ("lc_pbe_gws", "LR_HF(0.5) + GGA_X_PBE_ERF_GWS, PBE")):
        yield name, (xc, "none", None, 0.)
    for name, xc, w in (("b2plyp", GLOBAL, None),
                        ("lc_dh", LC, None),
                        ("lc_dh_lr_corr", LC, .3),
                        ("lc_dh_sr_lyp", RS, None),
                        ("rs_dh", RS, .3)):
        if name in ("b2plyp", "lc_dh", "rs_dh"):
            yield name + "_ref", (xc, "none", None, 0.)
        yield name, (xc, "mp2", w, .27)
    for name, w, lda in (("rsh_pbe_w0.3", .3, False), ("rsh_pbe_w0.5", .5, False),
                         ("rsh_lda_w0.5", .5, True)):
        xc = rsh(w, lda)
        yield name, (xc, "none", None, 0.)
        yield name + "_lrmp2", (xc, "mp2", w, 1.)
        yield name + "_lrdrpa", (xc, "drpa", w, 1.)


def independent_dh_methods():
    ax = 3 ** (-1. / 3.)
    ac = 1. / 3.
    # Same published QIDH coefficients; GWS SR-PBE is explicit and the
    # RSX model is not claimed to reproduce Gaussian's implementation.
    global_xc = f"{ax:.14f}*HF + {1-ax:.14f}*PBE, {1-ac:.14f}*PBE"
    rs_xc = (f"{ax:.14f}*SR_HF(0.27) + LR_HF(0.27) + "
             f"{1-ax:.14f}*GGA_X_PBE_ERF_GWS, {1-ac:.14f}*PBE")
    yield "pbe_qidh", (global_xc, "mp2", None, ac)
    yield "rsx_qidh_gws", (rs_xc, "mp2", None, ac)
    yield "cam_b3lyp", ("CAMB3LYP", "none", None, 0.)
    yield "wb97x", ("WB97X", "none", None, 0.)


def advanced_methods():
    yield "rsh_pbe_w0.5_lrccsd_t", (rsh(.5), "lrccsd_t", .5, 1.)
    yield "rsh_pbe_w0.5_bch2_hf_fixed", (rsh(.5), "bch2_hf_fixed", .5, 1.)
    yield "rsh_pbe_w0.5_bch2_rsh_fixed", (rsh(.5), "bch2_rsh_fixed", .5, 1.)


def lr_ccsd_t(ref, eri, w):
    """Fixed RSH determinant, LR two-electron residual, RSH canonical Fock."""
    # PySCF CCSD requires an HF container; explicitly preserve the RSH Fock.
    # The container is not an independent HF SCF calculation.
    lr_ref = ref.to_hf()
    lr_ref.mol = ref.mol.copy()
    lr_ref.mol.set_range_coulomb(w)
    lr_ref._eri = eri
    lr_ref.e_tot, lr_ref.converged = ref.e_tot, True
    lr_ref.get_veff = lambda mol=None, dm=None, *a, **kw: ref.get_veff(ref.mol, dm)
    obj = cc.ccsd.CCSD(lr_ref)
    obj.incore_complete = True
    obj.conv_tol, obj.conv_tol_normt, obj.max_cycle = 1e-10, 1e-7, 150
    eris = obj.ao2mo()
    np.testing.assert_allclose(eris.fock, np.diag(ref.mo_energy), rtol=0, atol=1e-6)
    eris.fock = np.diag(ref.mo_energy)
    eris.mo_energy = ref.mo_energy.copy()
    initial = obj.init_amps(eris)[0]
    np.testing.assert_allclose(initial, lr_mp2(ref, w), rtol=0, atol=1e-9)
    obj.kernel(eris=eris)
    ec = float(obj.e_corr + obj.ccsd_t(eris=eris)) if obj.converged else float(obj.e_corr)
    return ec, bool(obj.converged)


def previous_methods():
    # Reproducible old outputs; the existing OB solver starts from RHF.
    for name, xc, w in (("obdh", GLOBAL, None), ("lc_obdh", LC, None),
                        ("lc_obdh_lr_corr", LC, .3), ("lc_obdh_sr_lyp", RS, None),
                        ("rs_obdh", RS, .3)):
        yield name, (xc, "ob_hf_seed", w, .27)
    for name, w in (("rsh_pbe_w0.3", .3), ("rsh_pbe_w0.5", .5)):
        yield name + "_lrob_hf_fock", (rsh(w), "ob", w, 1.)
        yield name + "_lrob_rsh_fock", (rsh(w), "ob_rsh_fock", w, 1.)
    yield "ccsd_t", ("HF", "ccsd_t", None, 1.)


def drpa_corr(ref, eri):
    """Closed-shell direct RPA singlet trace formula with exact (ia|jb)."""
    occ = ref.mo_coeff[:, ref.mo_occ > 0]
    vir = ref.mo_coeff[:, ref.mo_occ == 0]
    gaps = (ref.mo_energy[ref.mo_occ == 0][None, :] -
            ref.mo_energy[ref.mo_occ > 0][:, None]).ravel()
    if not np.all(gaps > 0):
        raise ValueError("Non-positive occupied-virtual gap in dRPA")
    K = ao2mo.incore.general(eri, (occ, vir, occ, vir), compact=False).reshape(len(gaps), len(gaps))
    K = (K + K.T) * .5
    root = np.sqrt(gaps)
    squared = 4. * K * root[:, None] * root[None, :]
    squared[np.diag_indices_from(squared)] += gaps**2
    ev = np.linalg.eigvalsh(squared)
    if not np.all(ev > 0):
        raise ValueError("Non-positive dRPA excitation eigenvalue")
    return float(.5 * (np.sqrt(ev).sum() - gaps.sum() - 2 * np.trace(K)))


def eri_for(mol, cache, w):
    w = float(w or 0.)
    if w not in cache:
        with mol.with_range_coulomb(w):
            cache[w] = mol.intor("int2e", aosym="s8")
    return cache[w]


def get_ref(xc, hf, args, refs, cache):
    if xc in refs:
        return refs[xc]
    if xc == "LR_HF_HAMILTONIAN":
        lr_mol = hf.mol.copy()
        lr_mol.set_range_coulomb(.5)
        ref = scf.RHF(lr_mol)
        ref._eri = eri_for(hf.mol, cache, .5)
    else:
        ref = dft.RKS(hf.mol, xc=xc)
        ref.grids.level = args.grid
        cache_ks_jk(ref, cache)
    refs[xc] = scf_run(ref, hf.make_rdm1())
    return refs[xc]


def evaluate(name, spec, hf, args, refs, cache):
    xc, kind, w, a = spec
    if kind == "ob_hf_seed":
        ref = hf
    else:
        ref = get_ref(xc, hf, args, refs, cache)
    e_ref = float(ref.e_tot)
    if kind == "none":
        return e_ref, e_ref, 0., bool(ref.converged)
    if kind == "mp2":
        if w:
            # Keep orbital energies and orbitals from full-Hartree RSH.
            ec = lr_mp2(ref, w)
        else:
            ec = float(mp.MP2(ref).kernel(with_t2=False)[0])
        return e_ref + a * ec, e_ref, a * ec, True
    if kind == "drpa":
        ec = drpa_corr(ref, eri_for(hf.mol, cache, w))
        return e_ref + a * ec, e_ref, a * ec, True
    if kind == "lrccsd_t":
        ec, ok = lr_ccsd_t(ref, eri_for(hf.mol, cache, w), w)
        return e_ref + ec, e_ref, ec, ok
    if kind == "ccsd_t":
        obj = cc.CCSD(ref)
        obj.conv_tol, obj.conv_tol_normt = 1e-10, 1e-7
        obj.kernel()
        ec = float(obj.e_corr + obj.ccsd_t()) if obj.converged else float(obj.e_corr)
        return e_ref + ec, e_ref, ec, bool(obj.converged)
    if kind in ("bch2_hf_fixed", "bch2_rsh_fixed"):
        opts = dict(xc=xc, ac=a, omega_corr=w, grids_level=args.grid)
        obj = (RSHFockOBDH(ref).set(**opts) if kind == "bch2_rsh_fixed"
               else pycmf.OBDH(ref, **opts))
        if kind == "bch2_hf_fixed":
            cache_ks_jk(obj.get_ks(), cache)
        initial = obj.build(*obj._init_orbitals())
        np.testing.assert_allclose(initial.e_ref, ref.e_tot, rtol=0, atol=1e-9)
        if kind == "bch2_rsh_fixed":
            np.testing.assert_allclose(initial.e_corr, lr_mp2(ref, w), rtol=0, atol=1e-9)
        return float(initial.e_tot), float(initial.e_ref), float(initial.e_corr), True
    opts = dict(max_cycle=300, conv_tol=1e-11, conv_tol_grad=1e-7)
    if name == "obmp2":
        obj = pycmf.OBMP2(ref, **opts)
    else:
        opts.update(xc=xc, ac=a, omega_corr=w, grids_level=args.grid)
        if kind == "ob_rsh_fock":
            obj = RSHFockOBDH(ref).set(**opts)
            initial = obj.build(*obj._init_orbitals())
            np.testing.assert_allclose(initial.e_corr, lr_mp2(ref, w), rtol=0, atol=1e-9)
        else:
            obj = pycmf.OBDH(ref, **opts)
            cache_ks_jk(obj.get_ks(), cache)
    obj.kernel()
    return float(obj.e_tot), float(obj.e_ref), float(obj.e_tot - obj.e_ref), bool(obj.converged)


def point(system, r, cases, args):
    atom = {"He2": "He", "Ne2": "Ne"}[system]
    energies = {}
    geom = {"dimer": [(atom, (0, 0, 0)), (atom, (0, 0, r))],
            "fragment": [(atom, (0, 0, 0)), ("ghost-" + atom, (0, 0, r))]}
    if args.reflect:
        geom["mirror"] = [("ghost-" + atom, (0, 0, 0)), (atom, (0, 0, r))]
    for part, geometry in geom.items():
        mol = gto.M(atom=geometry, basis=args.basis, verbose=0, max_memory=args.max_memory)
        hf = scf_run(scf.RHF(mol))
        refs = {"HF": hf}
        cache = {0.: hf._eri} if hf._eri is not None else {}
        energies[part] = {}
        for name, spec in cases:
            try:
                e = evaluate(name, spec, hf, args, refs, cache)
                if not all(math.isfinite(v) for v in e[:3]):
                    raise ValueError("Nonfinite energy")
                energies[part][name] = e
                print(system, r, part, name, "ok" if e[-1] else "not_converged", flush=True)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                energies[part][name] = (None, None, None, False)
                print(system, r, part, name, "FAILED", str(exc), flush=True)
    rows = []
    for name, (xc, kind, w, a) in cases:
        d, m = energies["dimer"][name], energies["fragment"][name]
        m2 = energies.get("mirror", energies["fragment"])[name]
        ok = d[-1] and m[-1] and m2[-1]
        if args.reflect and ok:
            np.testing.assert_allclose(m[:3], m2[:3], rtol=0, atol=1e-8, err_msg=f"{system} {r} {name}")
        frag = [m[i] + m2[i] if m[i] is not None and m2[i] is not None else None for i in range(3)]
        delta = [KCAL_PER_HARTREE * (d[i] - frag[i]) if ok else None for i in range(3)]
        rows.append(dict(system=system, r_A=r, basis=args.basis, grid=args.grid, method=name,
                         xc=xc, correction=kind, omega_corr=w, ac=a, status="ok" if ok else "failed",
                         e_dimer_Eh=d[0], e_fragments_Eh=frag[0], e_ref_dimer_Eh=d[1],
                         e_ref_fragments_Eh=frag[1], e_corr_dimer_Eh=d[2], e_corr_fragments_Eh=frag[2],
                         interaction_kcal_mol=delta[0], reference_interaction_kcal_mol=delta[1],
                         correlation_interaction_kcal_mol=delta[2],
                         reflected=args.reflect, pyscf=pyscf_version, pycmf=pycmf.__version__,
                         libxc=dft.libxc.__version__))
    return rows


def merge(outdir):
    rows = []
    for f in sorted(outdir.glob("He2_*.csv")) + sorted(outdir.glob("Ne2_*.csv")):
        with f.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        raise SystemExit("No point CSVs found")
    ref = {(r["system"], r["r_A"], r["basis"]): float(r["interaction_kcal_mol"])
           for r in rows if r["method"] == "ccsd_t" and r["status"] == "ok"}
    for r in rows:
        value = ref.get((r["system"], r["r_A"], r["basis"]))
        r["ccsdt_interaction_kcal_mol"] = value
        r["interaction_error_kcal_mol"] = float(r["interaction_kcal_mol"]) - value if value is not None and r["status"] == "ok" else None
    with (outdir / "hierarchy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", choices=("He2", "Ne2"))
    p.add_argument("--distances", type=float, nargs="+")
    p.add_argument("--basis", default="aug-cc-pvtz")
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-memory", type=int, default=3000)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--controls-only", action="store_true", help="Omit already computed OB/CC reference curves")
    p.add_argument("--reflect", action="store_true")
    p.add_argument("--merge", action="store_true")
    all_methods = dict((*methods(), *independent_dh_methods(), *advanced_methods(), *previous_methods()))
    p.add_argument("--methods", nargs="+", choices=list(all_methods))
    args = p.parse_args()
    if args.merge:
        merge(args.outdir)
        return
    if not args.system:
        p.error("--system is required")
    cases = list((m, all_methods[m]) for m in args.methods) if args.methods else list(methods()) + list(independent_dh_methods()) + ([] if args.controls_only else list(advanced_methods()) + list(previous_methods()))
    lib.num_threads(args.threads)
    distances = args.distances or json.loads(INPUT.read_text())[args.system]["distances"]
    args.outdir.mkdir(parents=True, exist_ok=True)
    for r in distances:
        rows = point(args.system, r, cases, args)
        filename = args.outdir / f"{args.system}_{r:g}.csv"
        tmp = filename.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        os.replace(tmp, filename)


if __name__ == "__main__":
    main()
