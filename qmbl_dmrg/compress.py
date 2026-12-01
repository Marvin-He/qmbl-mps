"""Rewrite a verifier MPS file (MPS_FORMAT.md) with lossless HDF5 compression: gzip with the shuffle filter.

    python -m qmbl_dmrg.compress runs/<dir>/chi1024.qmbl.h5 runs/<dir>/chi1024.qmbl.gz.h5

The layout, the dtype and every value stay the same; only the storage on disk changes. gzip and shuffle are
built into every HDF5 library, and h5py decompresses on read, so a reader such as the verifier needs no change.
A dense MPS of a state with conserved S^z is mostly exact zeros (the blocks the symmetry forbids), which is
what compresses.
"""

import argparse
import hashlib
import json
import os
import time

import h5py
import numpy as np


def copy_attrs(src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def compress(src_path, dst_path, level=4):
    tmp = dst_path + ".tmp"
    with h5py.File(src_path, "r") as src, h5py.File(tmp, "w") as dst:
        copy_attrs(src, dst)

        def visit(name, obj):
            if isinstance(obj, h5py.Group):
                copy_attrs(obj, dst.require_group(name))
            elif isinstance(obj, h5py.Dataset):
                data = obj[()]
                if isinstance(data, np.ndarray) and data.size > 1024:
                    d = dst.create_dataset(name, data=data, compression="gzip", compression_opts=level, shuffle=True)
                else:
                    d = dst.create_dataset(name, data=data)
                copy_attrs(obj, d)

        src.visititems(visit)
    os.replace(tmp, dst_path)


def check_equal(a_path, b_path):
    with h5py.File(a_path, "r") as a, h5py.File(b_path, "r") as b:
        names = []
        a.visit(names.append)
        for n in names:
            if isinstance(a[n], h5py.Dataset):
                x, y = a[n][()], b[n][()]
                if not (np.array_equal(x, y) and getattr(x, "dtype", None) == getattr(y, "dtype", None)):
                    return f"dataset {n} differs"
        if dict(a.attrs) != dict(b.attrs):
            return "root attributes differ"
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--level", type=int, default=4)
    a = ap.parse_args()
    t = time.time()
    compress(a.src, a.dst, a.level)
    t_c = time.time() - t
    diff = check_equal(a.src, a.dst)
    print(json.dumps({"src_gb": round(os.path.getsize(a.src) / 1e9, 3), "dst_gb": round(os.path.getsize(a.dst) / 1e9, 3),
                      "seconds": round(t_c, 1), "identical_values": diff is None, "difference": diff,
                      "sha256": sha256(a.dst)}))


if __name__ == "__main__":
    main()
