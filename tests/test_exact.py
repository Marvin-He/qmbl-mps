"""DMRG against QMBL's exact energies on two 16-site instances (a few seconds each).

16 sites need chi = 2^8 = 256 at the middle cut to be exact, so DMRG must reproduce the
exact-diagonalisation energy to rounding. This checks the Hamiltonians, the Pauli factor 4
and the Hadamard rotation of the Ising model end to end.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("instance,chis", [("J1J2/square_16_P_0.5", "64,256"),
                                           ("TFIsing/square_16_O_3", "32,128")])
def test_dmrg_matches_exact(tmp_path, instance, chis):
    subprocess.run([sys.executable, "-m", "qmbl_dmrg.run", "--instance", instance, "--chis", chis,
                    "--threads", "2", "--out", str(tmp_path)], cwd=ROOT, check=True, capture_output=True)
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    last = rows[-1]
    assert abs(last["minus_exact_per_site"]) < 1e-10
    assert all(r["minus_exact_per_site"] > -1e-10 for r in rows)   # variational: never below exact
    assert (tmp_path / f"chi{last['chi']}.qmbl.h5").exists()
