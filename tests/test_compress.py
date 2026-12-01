"""Lossless compression of a verifier MPS file: same values, same attributes, smaller file."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qmbl_dmrg.compress import check_equal, compress  # noqa: E402


def test_compressed_file_has_identical_content(tmp_path):
    import subprocess
    subprocess.run([sys.executable, "-m", "qmbl_dmrg.run", "--instance", "J1J2/square_16_P_0.5", "--chis", "64",
                    "--threads", "2", "--max-sweeps", "4", "--out", str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True)
    src = tmp_path / "chi64.qmbl.h5"
    dst = tmp_path / "chi64.gz.qmbl.h5"
    compress(str(src), str(dst))
    assert check_equal(str(src), str(dst)) is None
    assert dst.stat().st_size < src.stat().st_size
