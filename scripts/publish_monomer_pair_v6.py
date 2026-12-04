"""Selectively publish or independently verify v6 results and seed-17 fold weights."""

import argparse
import os
import sys
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from monomer_pair_synergy.v6_pipeline import publish

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("publish", "verify"))
    from fcntl import LOCK_EX, LOCK_NB, flock

    from monomer_pair_synergy.v6_audit import RUN

    args = parser.parse_args()
    with (RUN / "execution.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        publish(args.command == "verify")
