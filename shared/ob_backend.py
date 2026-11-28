"""Configure pyCMF-v1 for the existing unrestricted benchmark protocols."""

import hashlib
from pathlib import Path

import numpy as np
import pycmf
from pyscf import scf
from pycmf.core.scf_loop import _diis_error
from pycmf.embed import EmbeddedOBDH, EmbeddedOBMP2

# The old benchmark solver uses this occupied–virtual Fock norm cutoff.
F_OV_TOL = 1e-6


def molecular_ob(mf, method, *, alpha=None, cycles=300, tol=1e-8,
                 grid=None, ob_df=None, shift=0., bch_order=2):
    """Keep the input HF operator and select fitting for the OB and KS terms."""
    options = dict(max_cycle=cycles, conv_tol=tol, conv_tol_grad=F_OV_TOL,
                   level_shift=shift, bch_order=bch_order)
    if method == 'obmp2':
        calc = pycmf.OBMP2(mf, **options)
    elif method == 'obdh':
        ax, ac = alpha
        calc = pycmf.OBDH(mf, ax=ax, ac=ac, grids_level=grid, **options)
    else:
        raise ValueError(f'Unknown molecular OB method: {method!r}')
    if ob_df is not None:
        calc.density_fit(with_df=ob_df)
        if method == 'obdh':
            # The old driver uses the OB fitting basis in its internal UKS,
            # which can differ from the one on the HF orbital carrier.
            ks = calc.get_ks().density_fit()
            ks.with_df = ob_df
            calc._ks = ks
    return calc


def obmp2_benchmark_energy(calc):
    """Reproduce the legacy total OBMP2 energy convention on the final density."""
    if calc.with_df is None:
        return float(calc.e_tot)
    # The legacy standard kernel recomputes the HF term using the OB fitting
    # basis. The self-consistent OB operator uses the original carrier instead.
    hf = calc.get_hf()
    evaluator = scf.UHF(calc.mol).density_fit()
    evaluator.with_df = calc.with_df
    energy_hf = evaluator.energy_tot(dm=calc.make_rdm1(), h1e=hf.get_hcore())
    return float(energy_hf + (calc.e_tot - calc.e_ref))


def embedded_ob(mf, method, *, active_atoms, alpha=None, xc_env=None,
                use_cl=True, n_shells=1, mu=1e6, cycles=300, tol=1e-8,
                diis_space=8):
    """Run the same high-/low-level functional combination as the old driver."""
    legacy_xc = None
    if alpha is not None:
        ax, ac = alpha
        legacy_xc = f'{ax:.10g}*HF + {1 - ax:.10g}*B88, {1 - ac:.10g}*LYP'
    # The old embedded OBDH uses the environment XC as its KS part.
    xc_env = xc_env or legacy_xc or 'b3lyp'
    options = dict(active_atoms=active_atoms, xc_env=xc_env, use_cl=use_cl,
                   n_shells=n_shells, mu=mu, max_cycle=cycles, conv_tol=tol,
                   conv_tol_grad=F_OV_TOL, diis_space=diis_space, bch_order=2)
    if method == 'obmp2':
        return EmbeddedOBMP2(mf, **options)
    if method == 'obdh':
        return EmbeddedOBDH(mf, xc=xc_env, ac=ac, **options)
    raise ValueError(f'Unknown embedded OB method: {method!r}')


def orbital_counts(calc):
    return dict(nocc=[int(np.count_nonzero(occ > 0)) for occ in calc.mo_occ],
                nmo=[coeff.shape[1] for coeff in calc.mo_coeff])


def source_hashes():
    """Include the solver and helpers in checkpoint provenance."""
    root = Path(pycmf.__file__).resolve().parent
    hashes = {f'pycmf/{p.relative_to(root).as_posix()}': hashlib.sha256(p.read_bytes()).hexdigest()
              for directory in ('core', 'mol', 'properties', 'embed')
              for p in sorted((root / directory).glob('*.py'))}
    for path in (Path(__file__), Path(__file__).with_name('projection.py')):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def source_fingerprint():
    return hashlib.sha256(repr(sorted(source_hashes().items())).encode()).hexdigest()


class IterationTrace:
    """Capture energies and diagnostics on the orbitals evaluated by v1."""

    def __init__(self, observe=None):
        self.observe = observe
        self.rows = []
        self.last_state = None

    def run(self, calc):
        original = calc.build
        overlap = calc._scf.get_ovlp()
        basis = None

        def build(mo_energy, mo_coeff, nocc):
            nonlocal basis
            if basis is None:
                basis = [c.copy() for c in mo_coeff]
            im = original(mo_energy, mo_coeff, nocc)
            previous = self.rows[-1]['energy'] if self.rows else None
            residual = _diis_error(im.fock_ao, im.dm_chan, [overlap] * len(nocc), basis)
            row = dict(cycle=len(self.rows) + 1, energy=float(im.e_tot),
                       correlation_printed_Ha=float(im.e_corr),
                       delta_energy_Ha=abs(float(im.e_tot) - previous) if previous is not None else None,
                       effective_fia=float(max(np.linalg.norm(f[:n, n:]) for f, n in zip(im.fock_mo, nocc))),
                       diis_residual_rms=float(np.sqrt(np.mean(np.abs(residual)**2))))
            if self.observe is not None:
                coeff = np.asarray(mo_coeff).copy()
                occ = np.asarray([np.arange(c.shape[1]) < n for c, n in zip(mo_coeff, nocc)], dtype=float)
                eps = np.asarray(mo_energy).copy()
                dm = np.asarray(im.dm_chan)
                self.last_state = dict(coeff=coeff, occ=occ, epsilon=eps, dm=dm)
                row.update(self.observe(self.last_state, im.blocks, calc.level_shift))
            self.rows.append(row)
            return im

        # Only wrap this benchmark instance for the duration of the solve.
        calc.build = build
        try:
            return float(calc.kernel())
        finally:
            del calc.build

    @property
    def last_iteration(self):
        if not self.rows:
            return None
        row = self.rows[-1]
        return {key: row[key] for key in (
            'cycle', 'delta_energy_Ha', 'effective_fia', 'diis_residual_rms')}
