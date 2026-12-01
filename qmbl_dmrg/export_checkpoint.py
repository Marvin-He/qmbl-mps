"""Export a saved TeNPy state (e.g. current.tenpy.h5 of an unfinished run) to the verifier's format.

    python -m qmbl_dmrg.export_checkpoint runs/<dir>/current.tenpy.h5 runs/<dir>/out.qmbl.h5 --threads 2

Recomputes the energy as <psi|H|psi> with our MPO (not the sweep's estimate) and states it in the file.
"""

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    from tenpy.tools import hdf5_io

    from .export import export
    from .models import build

    d = hdf5_io.load(a.state)
    psi, instance = d["psi"], d["instance"]
    M, order, factor, _, info = build(instance)
    psi.canonical_form()
    E = M.H_MPO.expectation_value(psi)
    export(a.out, psi, order, energy_total=factor * E, instance_id=instance, rotate_hadamard=info["rotate_hadamard"])
    print(json.dumps({"instance": instance, "chi_saved": d.get("chi"), "chi_max": int(max(psi.chi)),
                      "E_per_site": factor * E / info["per_site_divisor"], "E_total_qmbl": factor * E}))


if __name__ == "__main__":
    main()
