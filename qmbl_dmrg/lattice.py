"""Square-lattice geometry in QMBL's conventions, written independently of the verifier.

QMBL numbers the sites of an lx x ly lattice i = x * ly + y (verifier MPS_FORMAT.md, "Site order").
The MPS runs along a snake: y runs up in even columns x and down in odd ones, so consecutive
MPS sites are always nearest neighbours (Schollwöck 2011, Sec. 4 on 2D systems via a 1D path;
Stoudenmire & White, Annu. Rev. Condens. Matter Phys. 3, 111 (2012), Sec. 3).

tests/test_lattice.py checks these bond lists against the verifier's own (qrec_verify.hamiltonians),
so a geometry mistake here cannot hide behind a matching mistake there.
"""

from __future__ import annotations


def site(x: int, y: int, ly: int) -> int:
    return x * ly + y


def snake_order(lx: int, ly: int) -> list[int]:
    """order[k] = QMBL site of MPS position k."""
    return [site(x, y if x % 2 == 0 else ly - 1 - y, ly) for x in range(lx) for y in range(ly)]


def square_bonds(lx: int, ly: int, periodic: tuple[bool, bool]) -> tuple[list, list]:
    """Nearest-neighbour and next-nearest-neighbour bonds as sorted pairs of QMBL sites, each once.

    periodic[0] is the x axis, periodic[1] the y axis. A periodic axis needs length >= 3, otherwise
    a bond would appear twice.
    """
    for L, p in zip((lx, ly), periodic):
        if p and L < 3:
            raise ValueError("a periodic axis needs length >= 3")

    def partner(x, y, dx, dy):
        x2, y2 = x + dx, y + dy
        if not (0 <= x2 < lx):
            if not periodic[0]:
                return None
            x2 %= lx
        if not (0 <= y2 < ly):
            if not periodic[1]:
                return None
            y2 %= ly
        return site(x2, y2, ly)

    nn, nnn = set(), set()
    for x in range(lx):
        for y in range(ly):
            i = site(x, y, ly)
            for dx, dy in ((1, 0), (0, 1)):
                j = partner(x, y, dx, dy)
                if j is not None and j != i:
                    nn.add((min(i, j), max(i, j)))
            for dx, dy in ((1, 1), (1, -1)):
                j = partner(x, y, dx, dy)
                if j is not None and j != i:
                    nnn.add((min(i, j), max(i, j)))
    return sorted(nn), sorted(nnn)


def to_chain(bonds, order):
    """Bonds between QMBL sites -> bonds between MPS positions (k1 < k2)."""
    pos = {s: k for k, s in enumerate(order)}
    return sorted((min(pos[i], pos[j]), max(pos[i], pos[j])) for i, j in bonds)
