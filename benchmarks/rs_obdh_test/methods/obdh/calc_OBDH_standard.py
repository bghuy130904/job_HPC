"""Diatomic stretch curves for OBDH, LC/RS-OBDH and UCCSD(T)."""

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pyscf import __version__ as pyscf_version
from pyscf import cc, gto, lib, scf

BASE_METHODS = ("obdh", "lc_obdh", "rs_obdh", "ccsd_t")
METHODS = (*BASE_METHODS, "lc_obdh_lr_corr", "lc_obdh_sr_lyp")
KCAL_PER_HARTREE = 627.509474


def ob_options(method, args):
    ax, ac = args.alpha
    opts = {
        "ac": ac,
        "grids_level": args.grid,
        "max_cycle": args.ob_cycles,
        "conv_tol": args.ob_tol,
        "conv_tol_grad": args.ob_grad_tol,
    }
    if method == "obdh":
        return dict(opts, ax=ax)
    w = np.format_float_positional(args.omega, trim="-")
    x = f"{ax}*SR_HF({w}) + LR_HF({w}) + {1 - ax:.10f}*ITYH"
    c = f"{1 - ac:.10f}*LYP"
    if method in ("rs_obdh", "lc_obdh_sr_lyp"):
        c += f" + {ac}*GGA_C_LYPR"
    if method in ("rs_obdh", "lc_obdh_lr_corr"):
        opts["omega_corr"] = args.omega
    return dict(opts, xc=f"{x}, {c}")


def he_density(mol, seed):
    # Two alpha orbitals, one on each He. The beta orbital supplies the two seeds.
    atom = gto.M(atom="He 0 0 0", basis=mol.basis, max_memory=mol.max_memory, verbose=0)
    hf = atom.RHF().run(conv_tol=1e-12)
    if not hf.converged:
        raise RuntimeError("Atomic He SCF failed while building the seed")
    c = hf.mo_coeff[:, 0]
    a = np.r_[c, np.zeros_like(c)]
    b = np.r_[np.zeros_like(c), c]
    s = mol.intor_symmetric("int1e_ovlp")
    beta = a if seed == "loc" else a + b
    beta = beta / np.sqrt(beta @ s @ beta)
    orbitals = np.column_stack((a, b))
    alpha = orbitals @ np.linalg.solve(orbitals.T @ s @ orbitals, orbitals.T)
    return np.array((alpha, np.outer(beta, beta)))


def run_scf(mol, seed):
    mf = scf.RHF(mol) if seed == "rhf" else scf.UHF(mol)
    mf.max_cycle, mf.conv_tol, mf.conv_tol_grad = 200, 1e-10, 1e-6
    dm0 = he_density(mol, seed) if seed in ("sym", "loc") else None
    mf.kernel(dm0=dm0)
    if not mf.converged:
        optimized = mf.newton().run(mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = (
            optimized.mo_coeff,
            optimized.mo_occ,
            optimized.mo_energy,
        )
        mf.converged, mf.e_tot = optimized.converged, optimized.e_tot
    if mf.converged and seed == "standard":
        from projection import stabilize_scf

        stabilize_scf(mf)
    return mf


def population_A(obj, mf):
    dm = np.asarray(obj.make_rdm1())
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    end = mf.mol.aoslice_by_atom()[0, 3]
    return float((dm @ mf.get_ovlp()).diagonal()[:end].sum())


def calculate(mf, method, args, pycmf):
    if method == "ccsd_t":
        solver = cc.CCSD(mf)
        solver.max_cycle, solver.conv_tol, solver.conv_tol_normt = 150, 1e-9, 1e-7
        solver.kernel()
        if not math.isfinite(solver.e_tot):
            return {"status": "ccsd_nonfinite"}
        data = {"e_ccsd_Eh": float(solver.e_tot)}
        if not solver.converged:
            return dict(data, status="ccsd_not_converged")
        triples = float(solver.ccsd_t())
        if not math.isfinite(triples + solver.e_tot):
            return dict(data, status="triples_nonfinite")
        return dict(
            data,
            status="ok",
            e_triples_Eh=triples,
            e_tot_Eh=float(solver.e_tot + triples),
        )

    obj = pycmf.OBDH(mf, **ob_options(method, args))
    initial = obj.build(*obj._init_orbitals())
    obj.run()
    energy = float(obj.e_tot)
    if not math.isfinite(energy):
        return {"status": "ob_nonfinite"}
    data = {
        "status": "ok" if obj.converged else "ob_not_converged",
        "e_tot_Eh": energy,
        "e_ks_Eh": float(obj.e_ref),
        "s2_det": float(obj.spin_square()[0]),
        "population_A_det": population_A(obj, mf),
    }
    if math.isfinite(initial.e_corr) and math.isfinite(initial.e_ref):
        data.update(e_ob_corr_initial_Eh=float(initial.e_corr),
                    e_ks_initial_Eh=float(initial.e_ref))
    return data


def fragment_energies(spec, distance, methods, args, pycmf, stream):
    """Evaluate ionic asymptotes or ghost-basis monomers with the dimer methods."""
    counterpoise = spec.get("counterpoise", False)
    atoms = spec["atoms"]
    totals = dict.fromkeys(methods, 0.0)
    for index, (charge, spin) in enumerate(spec["fragments"]):
        if counterpoise:
            geometry = [
                (atom if i == index else f"ghost-{atom}", (0, 0, i * distance))
                for i, atom in enumerate(atoms)
            ]
        else:
            geometry = [(atoms[index], (0, 0, 0))]
        mol = gto.Mole()
        mol.stdout = stream
        mol.build(atom=geometry, basis=args.basis, charge=charge, spin=spin,
                  unit="Angstrom", max_memory=args.max_memory, verbose=4)
        mf = run_scf(mol, "standard" if spin else "rhf")
        if not mf.converged:
            raise RuntimeError(f"Fragment {index + 1} SCF did not converge")
        for method in methods:
            try:
                result = calculate(mf, method, args, pycmf)
                if result["status"] != "ok":
                    raise RuntimeError(f"Fragment {index + 1} {method}: {result['status']}")
                if totals[method] is not None:
                    totals[method] += result["e_tot_Eh"]
            except (RuntimeError, ValueError, ArithmeticError):
                traceback.print_exc(file=stream)
                totals[method] = None
    return totals


def save_rows(path, config, rows):
    # The summary may read an output while another array task is writing.
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(
            {"config": config, "rows": list(rows.values())},
            tmp,
            indent=2,
            allow_nan=False,
        )
        tmp.write("\n")
    Path(tmp.name).replace(path)


def run_system(name, spec, distances, args, pycmf, backend_id):
    out = args.outdir
    meta = out / f"curve_{name}.meta.json"
    config = {
        "spec": spec,
        "distances": distances,
        "basis": args.basis,
        "methods": list(args.methods),
        "alpha": list(args.alpha),
        "omega": args.omega,
        "grid": args.grid,
        "ob_cycles": args.ob_cycles,
        "ob_tol": args.ob_tol,
        "ob_grad_tol": args.ob_grad_tol,
        "pyscf": pyscf_version,
        "pycmf": pycmf.__version__,
        "backend_id": backend_id,
    }
    saved = {}
    if meta.exists():
        previous = json.loads(meta.read_text())
        if previous["config"] != config:
            raise SystemExit(f"{meta}: settings differ. Select a new output directory.")
        saved = {(r["r_A"], r["seed"], r["method"]): r for r in previous["rows"]}

    fragments = {}
    for distance in distances:
        for seed in spec["seeds"]:
            pending = [
                m
                for m in args.methods
                if saved.get((distance, seed, m), {}).get("status") != "ok"
                or saved.get((distance, seed, m), {}).get("fragment_status") == "failed"
            ]
            if not pending:
                continue
            log = out / "logs" / f"{name}_{distance:g}_{seed}.log"
            with log.open("a", encoding="utf-8") as stream:
                print(
                    f"\n{name} r={distance:g} Angstrom seed={seed} basis={args.basis}",
                    file=stream,
                )
                mol = gto.Mole()
                mol.stdout = stream
                mol.build(
                    atom=[
                        (a, (0, 0, i * distance)) for i, a in enumerate(spec["atoms"])
                    ],
                    unit="Angstrom",
                    spin=spec["spin"],
                    charge=spec["charge"],
                    basis=args.basis,
                    verbose=4,
                    max_memory=args.max_memory,
                )
                common = {
                    "system": name,
                    "atoms": " ".join(spec["atoms"]),
                    "charge": spec["charge"],
                    "spin": spec["spin"],
                    "r_A": distance,
                    "r0_A": spec["r0"],
                    "seed": seed,
                    "basis": args.basis,
                }
                try:
                    mf = run_scf(mol, seed)
                except (RuntimeError, ValueError, ArithmeticError):
                    traceback.print_exc(file=stream)
                    mf = None
                if mf is not None and mf.converged:
                    common.update(
                        e_hf_Eh=float(mf.e_tot),
                        s2_hf=float(mf.spin_square()[0]),
                        population_A_hf=population_A(mf, mf),
                    )
                if "fragments" in spec:
                    fragment_key = distance if spec.get("counterpoise") else None
                    if fragment_key not in fragments:
                        try:
                            fragments[fragment_key] = fragment_energies(
                                spec, distance, args.methods, args, pycmf, stream
                            )
                        except (RuntimeError, ValueError, ArithmeticError):
                            traceback.print_exc(file=stream)
                            fragments[fragment_key] = {}
                for method in pending:
                    row = dict(common, method=method)
                    if method != "ccsd_t":
                        row.update(ax=args.alpha[0], ac=args.alpha[1])
                        if method != "obdh":
                            row["omega"] = args.omega
                    if mf is None or not mf.converged:
                        row["status"] = (
                            "scf_error" if mf is None else "scf_not_converged"
                        )
                    else:
                        try:
                            row.update(calculate(mf, method, args, pycmf))
                        except (RuntimeError, ValueError, ArithmeticError):
                            traceback.print_exc(file=stream)
                            row["status"] = "method_error"
                    if "fragments" in spec:
                        energy = fragments[fragment_key].get(method)
                        row["fragment_status"] = "failed" if energy is None else "ok"
                        if energy is not None:
                            row["e_fragments_Eh"] = energy
                            if row["status"] == "ok":
                                row["interaction_kcal_mol"] = (
                                    row["e_tot_Eh"] - energy
                                ) * KCAL_PER_HARTREE
                    saved[(distance, seed, method)] = row
                    status = row["status"]
                    print(
                        f"{name} r={distance:g} seed={seed} {method}: {status} {row.get('e_tot_Eh', '')}"
                    )
                    save_rows(meta, config, saved)


def merge(args):
    def read(directory):
        return [
            row
            for p in sorted(directory.glob("curve_*.meta.json"))
            for row in json.loads(p.read_text())["rows"]
        ]

    def key(row):
        return tuple(
            row[k]
            for k in (
                "system",
                "atoms",
                "charge",
                "spin",
                "basis",
                "seed",
                "r0_A",
                "r_A",
                "method",
            )
        )

    def relative(row, table):
        at_r0 = table.get(key(dict(row, r_A=row["r0_A"])))
        if row["status"] == "ok" and at_r0 is not None and at_r0["status"] == "ok":
            return (row["e_tot_Eh"] - at_r0["e_tot_Eh"]) * KCAL_PER_HARTREE
        return None

    rows = read(args.outdir)
    if not rows:
        raise SystemExit(f"No curve metadata in {args.outdir}")
    references = read(args.ref_dir) if args.ref_dir else rows
    if not references:
        raise SystemExit(f"No curve metadata in reference directory {args.ref_dir}")
    table = {key(row): row for row in rows}
    ref_table = {key(row): row for row in references if row["method"] == "ccsd_t"}

    for row in rows:
        ref = ref_table.get(key(dict(row, method="ccsd_t")))
        delta = relative(row, table)
        ref_delta = relative(ref, ref_table) if ref else None
        row.update(
            deltaE_kcal_mol=delta,
            ref_status=ref["status"] if ref else "missing",
            ccsdt_deltaE_kcal_mol=ref_delta,
        )
        if delta is not None and ref_delta is not None:
            row["deltaE_error_kcal_mol"] = delta - ref_delta
        if ref and "interaction_kcal_mol" in ref:
            row["ccsdt_interaction_kcal_mol"] = ref["interaction_kcal_mol"]
            if "interaction_kcal_mol" in row:
                row["interaction_error_kcal_mol"] = (
                    row["interaction_kcal_mol"] - ref["interaction_kcal_mol"]
                )
        if row["status"] == "ok" and ref and ref["status"] == "ok":
            row["ccsdt_e_tot_Eh"] = ref["e_tot_Eh"]
            row["point_error_kcal_mol"] = (
                row["e_tot_Eh"] - ref["e_tot_Eh"]
            ) * KCAL_PER_HARTREE

    output = args.outdir / "curve.csv"
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"MERGE {len(rows)} rows: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=BASE_METHODS)
    parser.add_argument("--system", nargs="+")
    parser.add_argument("--distances", nargs="+", type=float)
    parser.add_argument("--basis", default="aug-cc-pvtz")
    parser.add_argument("--alpha", nargs=2, type=float, default=(0.53, 0.27))
    parser.add_argument("--omega", type=float, default=0.3)
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--ob-cycles", type=int, default=300)
    parser.add_argument("--ob-tol", type=float, default=1e-8)
    parser.add_argument("--ob-grad-tol", type=float, default=1e-6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-memory", type=int, default=3000)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--ref-dir", type=Path)
    args = parser.parse_args()
    if args.merge:
        merge(args)
        return
    if not args.input:
        parser.error("--input is required for calculations")
    if (
        not all(0 <= a <= 1 for a in args.alpha)
        or not math.isfinite(args.omega)
        or args.omega <= 0
    ):
        parser.error(
            "--alpha must be between 0 and 1 and --omega must be positive and finite"
        )
    if (
        min(
            args.threads, args.max_memory, args.ob_cycles, args.ob_tol, args.ob_grad_tol
        )
        <= 0
        or args.grid < 0
    ):
        parser.error(
            "Threads, memory, cycles and tolerances must be positive. Grid must be nonnegative."
        )
    systems = json.loads(args.input.read_text())
    selected = args.system or list(systems)
    if set(selected) - systems.keys():
        parser.error(f"Choose --system from: {', '.join(systems)}")
    if args.distances and (
        len(selected) != 1
        or set(args.distances) - set(systems[selected[0]]["distances"])
    ):
        parser.error("--distances requires one system and values from its input grid")
    import pycmf

    if {"rs_obdh", "lc_obdh_lr_corr"}.intersection(args.methods):
        from pycmf.mol.obdh import ROBDH

        if not hasattr(ROBDH, "omega_corr"):
            raise SystemExit(
                f"Install the RS-OBDH pyCMF-v1 branch. Current import: {pycmf.__file__}"
            )
    print(
        f"pyCMF {pycmf.__version__}: {pycmf.__file__} | PySCF {pyscf_version} | TMPDIR {lib.param.TMPDIR}"
    )
    lib.num_threads(args.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "shared"))
    from ob_backend import source_fingerprint

    backend_id = source_fingerprint()
    (args.outdir / "logs").mkdir(parents=True, exist_ok=True)
    for name in selected:
        spec = systems[name]
        distances = sorted(set(args.distances or spec["distances"]))
        run_system(name, spec, distances, args, pycmf, backend_id)


if __name__ == "__main__":
    main()
