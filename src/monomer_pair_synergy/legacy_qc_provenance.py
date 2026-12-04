"""Resolve the registered code identities of the first strict audit."""

from pathlib import Path

RUN_ID = "20261127T022759-a08121"
LOCAL_MANIFEST = "b5d91c485ce41fab5c92a502f952b256de28e64fd9521c80ff001c9d451d9310"
PUBLIC_MANIFEST = "b3e167f19759b58c6dc9b7b2a89bf727d517501b1d2bdcc7b978014c2b288188"
CLI = "scripts/monomer_pair_audit.py"
PACKAGE = "src/monomer_pair_synergy/"
CODE = {
    CLI: "9eaae83bb71c22d1eb3ee1d4ec15c64916f76c34be08f689daf9f66bb7688df0",
    PACKAGE + "audit.py": "ad9f1fcda528e060c8801d87e88ba2206a8f6833bf29591303a028e165983151",
    PACKAGE + "public_audit.py": "cf470535c5348cb600f9b99fed308b0a5a9c9ba3c4b6838a13f9174b2844b5ca",
    PACKAGE + "qc_gate.py": "6c981fece75658f6b67cee93e06a74ef0aa5ea113c57fa71a8b14916ab731577",
}
LOCAL_CODE = {
    **{name: digest for name, digest in CODE.items() if not name.endswith("public_audit.py")},
    CLI: "4200385b4ff1c61b771e44f23be20beaa286a734fe417526675ff83a9563d2cc",
    PACKAGE + "audit.py": "bd8749541c92bc2920e1a5987b9cbd9d6eadf0fa961f013813ff4a890db808ff",
}


def manifest_digest(path, root, sha, *, local):
    digest = sha(path)
    original = root / "runs" / RUN_ID / "audit"
    original = original / ("local/input_manifest.json" if local else "manifest.json")
    expected = LOCAL_MANIFEST if local else PUBLIC_MANIFEST
    if path.resolve() == original and digest != expected:
        raise ValueError(f"Frozen manifest fingerprint mismatch: {path}")
    return digest


def matches_code(path, expected, root, digest, sha, *, local):
    registered = LOCAL_CODE if local else CODE
    if digest != (LOCAL_MANIFEST if local else PUBLIC_MANIFEST):
        return False
    relative = str(path.relative_to(root)) if path.is_relative_to(root) else None
    if registered.get(relative) != expected:
        return False
    if local and relative in {CLI, PACKAGE + "audit.py"}:
        archived = root / "runs" / RUN_ID / "audit/local/code_snapshot" / path.name
    else:
        archived = Path(__file__).resolve().parent / "_v1_sources" / RUN_ID / (path.name + ".txt")
    return archived.is_file() and sha(archived) == expected
