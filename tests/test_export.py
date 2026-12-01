"""The streaming, compressed export gives the same file content as the verifier's own adapters."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tenpy.algorithms import dmrg  # noqa: E402
from tenpy.networks.mps import MPS  # noqa: E402

from qmbl_dmrg.compress import check_equal  # noqa: E402
from qmbl_dmrg.export import export, export_dense  # noqa: E402
from qmbl_dmrg.models import build  # noqa: E402


@pytest.mark.parametrize("instance", ["J1J2/square_16_P_0.5", "TFIsing/square_16_O_3"])
def test_streaming_export_matches_the_adapters(tmp_path, instance):
    M, order, factor, init, info = build(instance)
    psi = MPS.from_product_state(M.lat.mps_sites(), init, bc="finite")
    dmrg.TwoSiteDMRGEngine(psi, M, {"trunc_params": {"chi_max": 32}, "max_sweeps": 3, "min_sweeps": 2,
                                     "max_trunc_err": 1.0}).run()
    E = factor * M.H_MPO.expectation_value(psi)
    kw = dict(energy_total=E, instance_id=instance, rotate_hadamard=info["rotate_hadamard"], producer="test")
    export_dense(tmp_path / "dense.qmbl.h5", psi, order, **kw)
    export(tmp_path / "stream.qmbl.h5", psi, order, **kw)
    assert check_equal(str(tmp_path / "dense.qmbl.h5"), str(tmp_path / "stream.qmbl.h5")) is None
