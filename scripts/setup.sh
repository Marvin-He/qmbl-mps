#!/bin/sh
# Clone the QMBL verifier and QMBL's data at fixed commits into external/ and make a Python 3.13 environment
# with the verifier's pinned packages (requirements.txt is a copy of theirs).
set -eu
cd "$(dirname "$0")/.."
VERIFIER_COMMIT=382be16   # 2026-11-24
QMBL_COMMIT=fb70465       # 2026-11-29
mkdir -p external
[ -d external/verifier ] || git clone -q https://github.com/quantum-many-body-leaderboard/verifier.git external/verifier
git -C external/verifier checkout -q "$VERIFIER_COMMIT"
[ -d external/qmbl ] || git clone -q https://github.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard.git external/qmbl
git -C external/qmbl checkout -q "$QMBL_COMMIT"
uv venv -q --python 3.13 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt pytest
