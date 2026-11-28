"""Check embedded properties with and without unequal spin MO counts."""

import numpy as np
import pytest
from pycmf.embed import EmbeddedOBDH, EmbeddedOBMP2
from pyscf import df, gto, scf

from shared.embedded_properties import dipole, make_rdm1_ao


@pytest.fixture(scope="module")
def oh_he():
    mol = gto.M(
        atom="O 0 0 0; H 0 0 0.97; He 0.3 2.9 0.1",
        basis="6-31g", spin=1, verbose=0,
    )
    return scf.UHF(mol).density_fit(auxbasis=df.make_auxbasis(mol)).run()


@pytest.mark.filterwarnings("ignore::pycmf.core.status.ExperimentalWarning")
@pytest.mark.parametrize("solver", [EmbeddedOBMP2, EmbeddedOBDH])
@pytest.mark.parametrize("use_cl", [False, True], ids=["no-cl", "cl1"])
def test_embedded_ao_properties(oh_he, solver, use_cl):
    calc = solver(oh_he, active_atoms=[0, 1], xc_env="b3lyp",
                  use_cl=use_cl, n_shells=1)
    calc.kernel()
    assert calc.converged
    nmo_a, nmo_b = (coeff.shape[1] for coeff in calc.mo_coeff)
    assert (nmo_a != nmo_b) == use_cl

    overlap = oh_he.get_ovlp()
    for scale, correlated in [(0.0, False), (1.0, True)]:
        dm = make_rdm1_ao(calc, t2_scale=scale)
        dm_active = make_rdm1_ao(calc, t2_scale=scale, with_env=False)
        np.testing.assert_allclose(dm, dm.transpose(0, 2, 1), atol=1e-12)
        np.testing.assert_allclose(np.einsum("sij,ji->s", dm, overlap),
                                   oh_he.mol.nelec, rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.einsum("sij,ji->s", dm_active, overlap),
                                   calc.nelec_sub, rtol=0, atol=1e-8)
        mu = dipole(calc, t2_scale=scale)
        assert mu.shape == (3,) and np.isfinite(mu).all()

        if not use_cl:
            np.testing.assert_allclose(dm, calc.make_rdm1(correlated=correlated),
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                mu, calc.dip_moment(correlated=correlated, verbose=0),
                rtol=0, atol=1e-10,
            )

    det = make_rdm1_ao(calc)
    t2 = make_rdm1_ao(calc, t2_scale=1.0)
    assert np.linalg.norm(t2 - det) > 1e-5
    np.testing.assert_allclose(make_rdm1_ao(calc, t2_scale=0.4),
                               det + 0.4 * (t2 - det), rtol=0, atol=1e-12)
