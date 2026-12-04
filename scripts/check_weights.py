"""Verify archived bytes and run a synthetic two-member CPU forward per fold."""
import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from monomer_pair_synergy.model import DBARConfig, DBARNet


@torch.inference_mode()
def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = payload["metadata"]
    cfg = DBARConfig(**meta["architecture"])
    model = DBARNet(cfg, aux_omics_dim=meta["aux_dim"])
    model.load_state_dict(payload["state"], strict=True)
    model.eval()
    mask = torch.ones(1, 2, dtype=torch.bool)
    panel = torch.zeros(1, 2, cfg.bio_panel_dim)
    result = model(torch.zeros(1, 2, cfg.chem_dim), mask, panel, panel.bool(),
                   torch.ones(1, 2), mask, torch.zeros(1, cfg.ctx_dim))
    output = result["y_comb"]
    if output.shape != (1, cfg.num_endpoints) or not torch.isfinite(output).all():
        raise ValueError(f"Invalid forward output for {path.name}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    weights = ROOT / "weights"
    entries = (weights / "SHA256SUMS").read_text().splitlines()
    for line in entries:
        digest, name = line.split()
        check(weights / name, digest)
    print(f"Verified {len(entries)} checkpoints and synthetic forward passes.")
