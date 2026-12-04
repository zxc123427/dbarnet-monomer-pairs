"""Train, forecast or verify the fixed v6 experiment."""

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "forecast", "verify"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    from fcntl import LOCK_EX, LOCK_NB, flock

    from monomer_pair_synergy.v6_audit import RUN

    RUN.mkdir(exist_ok=True)
    lock = (RUN / "execution.lock").open("a")
    flock(lock, LOCK_EX | LOCK_NB)
    if args.command == "train":
        from monomer_pair_synergy.v6_training import train

        train(args.workers)
    elif args.command == "forecast":
        from monomer_pair_synergy.v6_forecast import forecast
        from monomer_pair_synergy.v6_pipeline import finalize, verify

        if (RUN / "candidate_manifest.json").exists():
            verify()
        else:
            forecast()
            finalize()
    else:
        from monomer_pair_synergy.v6_pipeline import verify

        verify()
