"""Write a TeNPy MPS in the verifier's HDF5 format (external/verifier/MPS_FORMAT.md).

`export` writes one tensor at a time, with lossless gzip + shuffle compression, so its memory stays at one
dense tensor (a 12 x 12 state at chi 2048 is 9.7 GB dense). It builds each tensor as the verifier's TeNPy adapter
does (mps_tenpy.tenpy_tensors: local states by label, the norm on the first tensor) and writes the layout and
attributes of the verifier's mps_numpy.write_mps. tests/test_export.py checks that both give the same content.
`export_dense` is the earlier path through the adapters themselves, kept for that test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "verifier" / "adapters"))

from mps_numpy import FORMAT, FORMAT_VERSION, write_mps  # noqa: E402
from mps_tenpy import LABELS, _basis, tenpy_tensors  # noqa: E402

HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)


def _producer(producer):
    import tenpy
    return producer or f"qmbl-dmrg, TeNPy {tenpy.__version__}"


def export_dense(path, psi, site_order, *, energy_total, instance_id, rotate_hadamard=False, producer=None):
    tensors, basis = tenpy_tensors(psi)
    if rotate_hadamard:
        # A'[:, s', :] = sum_s H[s', s] A[:, s, :]  (models.py: undoes the sx <-> sz rotation)
        tensors = [np.einsum("ts,lsr->ltr", HADAMARD, a) for a in tensors]
    return write_mps(str(path), tensors, list(site_order), basis, energy=float(energy_total),
                     instance_id=instance_id, producer=_producer(producer))


def _tensor(psi, k, basis):
    """Tensor k as mps_tenpy.tenpy_tensors builds it: (vL, p, vR), local states in the format's order."""
    site = psi.sites[k]
    perm = [site.state_labels[lab] for lab in LABELS[basis]]
    B = psi.get_B(k, form="Th" if k == 0 else "B").transpose(["vL", "p", "vR"])
    a = B.to_ndarray()[:, perm, :]
    if k == 0:
        a = a * psi.norm
    return a


def export(path, psi, site_order, *, energy_total, instance_id, rotate_hadamard=False, producer=None, level=4):
    import h5py
    if psi.bc != "finite":
        raise ValueError("only finite MPS")
    n = psi.L
    basis = _basis(psi.sites[0])
    order = np.asarray(site_order, dtype=np.int64)
    if sorted(order.tolist()) != list(range(n)):
        raise ValueError("site_order must be a permutation of 0..n-1 with one entry per tensor")
    tmp = str(path) + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.attrs["format"] = FORMAT
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["local_basis"] = basis
        f.attrs["n_sites"] = n
        f.attrs["instance_id"] = instance_id
        f.attrs["energy"] = float(energy_total)
        f.attrs["producer"] = _producer(producer)
        f.create_dataset("site_order", data=order)
        g = f.create_group("tensors")
        right = 1
        for k in range(n):
            if _basis(psi.sites[k]) != basis:
                raise TypeError("all sites must be of one type")
            a = _tensor(psi, k, basis)
            if rotate_hadamard:
                a = np.einsum("ts,lsr->ltr", HADAMARD, a)
            if a.shape[0] != right:
                raise ValueError(f"bond between tensors {k - 1} and {k} does not match")
            right = a.shape[2]
            a = np.ascontiguousarray(a, dtype=np.complex128 if np.iscomplexobj(a) else np.float64)
            kw = dict(compression="gzip", compression_opts=level, shuffle=True) if a.size > 1024 else {}
            g.create_dataset(str(k), data=a, **kw)
            del a
        if right != 1:
            raise ValueError("the outer bonds must have dimension 1")
    Path(tmp).replace(path)
    return str(path)
