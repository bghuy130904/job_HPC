"""AO density and full-system dipole for converged pyCMF-v1 embedding.

Validated with pyCMF-v1 8d4ed334 and PySCF 2.15.1. The solver's alpha and
beta MO arrays may have different lengths after concentric localization.
"""

import numpy as np
from pycmf.mol.bch import density_intermediates
from pyscf.scf.hf import dip_moment as pyscf_dip_moment


def make_rdm1_ao(calc, *, t2_scale=0.0, with_env=True):
    """Return alpha and beta AO densities for a converged embedded OB solver.

    Use t2_scale=0 for the OB determinant and 1 for the unrelaxed T2
    correction. Use the actual a_c in t2_scale for the job_HPC OBDH
    scaled-T2 convention. With with_env=False only the active electrons
    contribute, expressed in the full-system AO basis.
    """
    if not calc.converged:
        raise ValueError("Run the embedded OB solver to convergence first.")
    if not np.isfinite(t2_scale):
        raise ValueError("t2_scale must be finite.")

    coeff = tuple(np.asarray(channel) for channel in calc.mo_coeff)
    occupied = tuple(np.asarray(channel) > 0 for channel in calc.mo_occ)
    density = []
    for orbitals, mask in zip(coeff, occupied):
        c_occ = orbitals[:, mask]
        density.append(c_occ @ c_occ.conj().T)

    if t2_scale != 0:
        rdm_blocks = calc.get_intermediates().rdm
        if rdm_blocks is None:
            energies = [np.asarray(channel) for channel in calc.mo_energy]
            nocc = [int(mask.sum()) for mask in occupied]
            blocks = calc.make_amplitudes(energies, list(coeff), nocc)
            rdm_blocks = density_intermediates(blocks, len(coeff))
        r_occ, r_vir = rdm_blocks
        for spin, (orbitals, mask) in enumerate(zip(coeff, occupied)):
            if isinstance(r_occ[spin], np.ndarray):
                c_occ, c_vir = orbitals[:, mask], orbitals[:, ~mask]
                oo = (r_occ[spin] + r_occ[spin].conj().T) / 2
                vv = (r_vir[spin] + r_vir[spin].conj().T) / 2
                density[spin] += t2_scale * (
                    c_vir @ vv @ c_vir.conj().T - c_occ @ oo @ c_occ.conj().T
                )

    density = np.stack(density)
    # pyCMF-v1 retains the frozen environment densities in the AO basis.
    return density + calc._dm_env if with_env else density


def dipole(calc, *, t2_scale=0.0, origin=None, unit="Debye"):
    """Return the signed full-system dipole (x, y, z).

    origin is in Bohr and defaults to the Cartesian origin. The nuclear
    term uses the original full molecule, consistent with the full density.
    """
    dm_total = make_rdm1_ao(calc, t2_scale=t2_scale).sum(axis=0)
    return pyscf_dip_moment(
        calc._mf_full.mol, dm_total, unit=unit, origin=origin, verbose=0
    )
