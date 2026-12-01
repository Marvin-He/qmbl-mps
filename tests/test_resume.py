"""Resuming from a state saved between sweeps while the mixer is on (the crash of 2026-11-22)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tenpy.algorithms import dmrg  # noqa: E402
from tenpy.networks.mps import MPS  # noqa: E402
from tenpy.tools import hdf5_io  # noqa: E402

from qmbl_dmrg.models import build  # noqa: E402
from qmbl_dmrg.run import load_state  # noqa: E402


def test_load_state_gives_a_state_dmrg_can_resume_from(tmp_path):
    M, order, factor, init, info = build("Heisenberg/square_36_O")
    psi = MPS.from_product_state(M.lat.mps_sites(), init, bc="finite")
    saved = tmp_path / "current.tenpy.h5"
    opts = {"trunc_params": {"chi_max": 64, "svd_min": 1e-12}, "mixer": True, "max_sweeps": 2, "min_sweeps": 2,
            "mixer_params": {"amplitude": 1e-3, "disable_after": 10}, "max_trunc_err": 1.0}
    eng = dmrg.TwoSiteDMRGEngine(psi, M, opts)
    eng.checkpoint.connect(lambda alg: hdf5_io.save({"psi": alg.psi}, str(saved)))
    eng.run()
    E_saved = M.H_MPO.expectation_value(hdf5_io.load(str(saved))["psi"])
    psi2 = load_state(saved)
    psi2.entanglement_entropy()                      # raised before canonical_form on 2026-11-22
    assert abs(M.H_MPO.expectation_value(psi2) - E_saved) < 1e-9
    eng2 = dmrg.TwoSiteDMRGEngine(psi2, M, dict(opts, max_sweeps=1, min_sweeps=1))
    E, _ = eng2.run()
    assert E <= E_saved + 1e-9
