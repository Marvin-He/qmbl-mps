"""Our bond lists and snake order against the verifier's, which build QMBL's Hamiltonians."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "verifier"))
sys.path.insert(0, str(ROOT / "external" / "verifier" / "adapters"))

from qmbl_dmrg.lattice import snake_order, square_bonds  # noqa: E402


@pytest.mark.parametrize("lx,ly,periodic", [(4, 4, (True, True)), (6, 6, (False, False)),
                                            (8, 8, (False, False)), (10, 10, (False, False)),
                                            (12, 12, (False, False))])
def test_bonds_match_verifier(lx, ly, periodic):
    from qrec_verify.hamiltonians import square_bonds as ver_bonds
    axes = tuple("P" if p else "O" for p in periodic)
    vnn, vnnn = ver_bonds(lx, ly, axes)
    norm = lambda bs: sorted((min(i, j), max(i, j)) for i, j, *_ in bs)  # noqa: E731
    nn, nnn = square_bonds(lx, ly, periodic)
    assert nn == norm(vnn)
    assert nnn == norm(vnnn)


@pytest.mark.parametrize("lx,ly", [(4, 4), (8, 8), (10, 10)])
def test_snake_matches_verifier_and_is_a_path(lx, ly):
    from mps_numpy import snake_order as ver_snake
    order = snake_order(lx, ly)
    assert order == list(ver_snake(lx, ly))
    assert sorted(order) == list(range(lx * ly))
    nn, _ = square_bonds(lx, ly, (False, False))
    nn = set(nn)
    for a, b in zip(order, order[1:]):
        assert (min(a, b), max(a, b)) in nn   # consecutive MPS sites are lattice neighbours
