"""QMBL instances as TeNPy models on a snake-ordered chain.

Hamiltonians, as the verifier defines them (verifier qrec_verify/hamiltonians.py, MPS_FORMAT.md):

- Heisenberg / J1-J2 (Pauli units): H = J1 sum_<ij> s_i.s_j + J2 sum_<<ij>> s_i.s_j, s = Pauli matrices.
  Here we build it with spin operators S = s / 2, so H_here = H_QMBL / 4, and the energy stated in
  the file is 4 * E_here. Conserves total S^z (U(1)); the ground state has S^z = 0.
- Transverse-field Ising (Pauli units): H = - sum_<ij> sz_i sz_j - h sum_i sx_i.
  This conserves no S^z, only the global spin flip prod_i sx_i (a Z2 parity). TeNPy can use a Z2
  charge only when it is diagonal, so we build the rotated Hamiltonian
  H_rot = - sum_<ij> sx_i sx_j - h sum_i sz_i, whose parity is prod_i sz_i, and rotate the state back
  with a Hadamard on every site at export (export.py). The Hadamard maps sx <-> sz, so the energy is
  the same; the ground state lies in the even sector.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from tenpy.models.lattice import Chain
from tenpy.models.model import CouplingMPOModel
from tenpy.networks.site import SpinHalfSite

from .lattice import snake_order, square_bonds, to_chain

ROOT = Path(__file__).resolve().parents[1]
QMBL_DATA = ROOT / "external" / "qmbl" / "data"


def load_instance(instance_id: str) -> dict:
    return json.loads((QMBL_DATA / f"{instance_id}.json").read_text())


def instance_geometry(inst: dict):
    """(lx, ly, periodic) for QMBL's square instances, e.g. square_64_O = 8 x 8 open."""
    if inst["lattice"] != "square":
        raise NotImplementedError(f"lattice {inst['lattice']!r}")
    n = inst["n_sites"]
    L = math.isqrt(n)
    if L * L != n:
        raise ValueError(f"square lattice with {n} sites")
    b = inst["boundary"]
    if b not in ("O", "P"):
        raise NotImplementedError(f"boundary {b!r}")
    return L, L, (b == "P", b == "P")


class _BondModel(CouplingMPOModel):
    """A finite chain of N spin-1/2 sites with explicit couplings between MPS positions."""

    def init_sites(self, model_params):
        return SpinHalfSite(conserve=model_params.get("conserve", None))

    def init_lattice(self, model_params):
        site = self.init_sites(model_params)
        return Chain(model_params.get("N", None), site, bc="open", bc_MPS="finite")


class J1J2Model(_BondModel):
    """sum_b J_b S_k1 . S_k2, with S.S = Sz Sz + (S+ S- + S- S+) / 2."""

    def init_terms(self, model_params):
        for k1, k2, J in model_params.get("couplings", None):
            self.add_coupling_term(J, k1, k2, "Sz", "Sz")
            self.add_coupling_term(0.5 * J, k1, k2, "Sp", "Sm")
            self.add_coupling_term(0.5 * J, k1, k2, "Sm", "Sp")


class RotatedTFIModel(_BondModel):
    """- sum_b sx_k1 sx_k2 - h sum_k sz_k (Pauli), the Hadamard-rotated QMBL Hamiltonian."""

    def init_terms(self, model_params):
        h = model_params.get("h", None)
        for k in range(model_params.get("N", None)):
            self.add_onsite_term(-h, k, "Sigmaz")
        for k1, k2, _ in model_params.get("couplings", None):
            self.add_coupling_term(-1.0, k1, k2, "Sigmax", "Sigmax")


def build(instance_id: str):
    """(TeNPy model, site_order, energy factor to QMBL total units, initial product state, info)."""
    inst = load_instance(instance_id)
    lx, ly, periodic = instance_geometry(inst)
    order = snake_order(lx, ly)
    nn, nnn = square_bonds(lx, ly, periodic)
    N = lx * ly
    model = inst["model"]
    if model in ("Heisenberg", "J1J2"):
        J2 = float(inst["params"].get("J2", 0.0)) if model == "J1J2" else 0.0
        couplings = [(a, b, 1.0) for a, b in to_chain(nn, order)]
        if J2:
            couplings += [(a, b, J2) for a, b in to_chain(nnn, order)]
        M = J1J2Model({"N": N, "couplings": couplings, "conserve": "Sz"})
        # Neel along the snake: consecutive MPS sites are neighbours, so this is the checkerboard.
        init = ["up" if k % 2 == 0 else "down" for k in range(N)]
        factor = 4.0      # S units -> Pauli units
        rotate = False
    elif model == "TFIsing":
        h = float(inst["params"]["h"])
        couplings = [(a, b, 1.0) for a, b in to_chain(nn, order)]
        M = RotatedTFIModel({"N": N, "couplings": couplings, "h": h, "conserve": "parity"})
        init = ["up"] * N   # all sz = +1 in the rotated frame: the field's favourite, even parity
        factor = 1.0      # already Pauli units
        rotate = True
    else:
        raise NotImplementedError(model)
    # QMBL prints S.S per site for spin models (Pauli total / 4N) and Pauli total / N for TFIsing
    # (qmbl.org API: per_site_divisor 4N and N; checked against the ED rows of the check instances).
    divisor = 4 * N if model in ("Heisenberg", "J1J2") else N
    exact = [r["energy"] for r in inst["rows"] if r.get("bound_type") == "exact"]
    info = {"lx": lx, "ly": ly, "periodic": periodic, "n_bonds": len(couplings), "model": model,
            "per_site_divisor": divisor, "rotate_hadamard": rotate,
            "exact_per_site": exact[0] / divisor if exact else None}
    return M, order, factor, init, info
