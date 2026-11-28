"""Projection-based embedding helpers for the existing one-shot PySCF methods."""

import numpy as np
from pyscf import dft
from pycmf.embed.partition import spade_partition as partition_occupied


def run_full_dft(mol, xc, df_obj=None):
    ks = dft.UKS(mol).density_fit()
    ks.xc = xc
    ks.verbose = mol.verbose
    if df_obj is not None:
        ks.with_df = df_obj
    ks.grids.level = 3
    ks.kernel()
    return ks


def spade_partition(mol, overlap, coeff, active_atoms, verbose=False, label='Alpha'):
    active, environment = partition_occupied(mol, overlap, coeff, active_atoms)
    if verbose:
        print(f'   [SPADE-{label}] Active orbitals: {active.shape[1]}')
    return active, environment


def build_density_matrix(coeff):
    return coeff @ coeff.conj().T


def build_embedding_potential(mol, xc, overlap, mu, ks, dm_env, dm_active):
    veff_full = ks.get_veff(mol, ks.make_rdm1())
    # Preserve the benchmark convention of building a separate UKS grid for A.
    ks_active = dft.UKS(mol).density_fit()
    ks_active.xc = xc
    ks_active.verbose = mol.verbose
    ks_active.with_df = ks.with_df
    veff_active = ks_active.get_veff(mol, np.asarray(dm_active))
    projector = [overlap @ dm @ overlap for dm in dm_env]
    return np.asarray(veff_full) - np.asarray(veff_active) + mu * np.asarray(projector), projector


def stabilize_scf(mf, max_macro_cycles=5, verbose=True):
    """Follow unstable SCF orbitals with the same PySCF Newton procedure."""
    for cycle in range(max_macro_cycles):
        mo, _, stable, _ = mf.stability(return_status=True)
        if stable:
            return mf
        if verbose:
            print(f'   SCF unstable at macro-cycle {cycle + 1}. Starting Newton SCF.')
        optimized = mf.newton()
        optimized.kernel(mo_coeff=mo, mo_occ=mf.mo_occ)
        for name in ('mo_coeff', 'mo_energy', 'mo_occ', 'e_tot', 'converged'):
            setattr(mf, name, getattr(optimized, name))
        if verbose and not mf.converged:
            print('   Newton SCF did not converge this macro-cycle.')
    if verbose:
        print(f'   Reached the SCF stability limit of {max_macro_cycles} macro-cycles.')
    return mf
