# qmbl-mps

DMRG ground states of the open square-lattice J1-J2 model for the Open Problems track of the Quantum Many-Body Leaderboard (QMBL, https://qmbl.org). The states are matrix product states in the HDF5 format of QMBL's verifier.

## Method

Two-site DMRG (White, PRL 69, 2863 (1992). In MPS language Schollwöck, Ann. Phys. 326, 96 (2011)) with TeNPy 1.1.1 (Hauschild and Pollmann, SciPost Phys. Lect. Notes 5 (2018)) and its subspace expansion (Hubig et al., PRB 91, 155115 (2015)) in the first sweeps of each bond dimension. The total Sz is conserved. The MPS runs along a snake through the lattice (Stoudenmire and White, Annu. Rev. Condens. Matter Phys. 3, 111 (2012)).

The Hamiltonian, the site numbering and the units are QMBL's. The tests compare the bond lists with the verifier's and the DMRG energies with QMBL's exact energies on two 16-site instances.

## Run

    scripts/setup.sh
    .venv/bin/python -m pytest -q tests
    .venv/bin/python -m qmbl_dmrg.run --instance J1J2/square_64_O_0.5 --chis 256,512,1024 --threads 4 --max-E-err 1e-7 --max-S-err 1e-4 --out runs/J1J2_square_64_O_0.5

`--env-on-disk DIR` keeps the DMRG environments on disk. The 10 x 10 states from bond dimension 1536 on were computed this way on a laptop with 24 GB of memory. The same holds for the 12 x 12 state from bond dimension 1024 on. `--resume` continues a stopped run.

To score a state with the verifier:

    .venv/bin/python external/verifier/op_verify.py mps-score --instance-file external/qmbl/data/J1J2/square_64_O_0.5.json --mps runs/J1J2_square_64_O_0.5/chi1024.qmbl.h5 --seed 1

## Licence

MIT for the code. It uses the verifier's adapters (Apache 2.0), which `scripts/setup.sh` downloads.

## AI involvement

Claude Opus 5.5 in Claude Code wrote the code and ran it. I set the goal and the first targets, approved the plan and decided what to submit.
