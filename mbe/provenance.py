"""Fingerprints of the source behind a run, so a saved result can be traced to its code."""
import hashlib

from .legacy import ROOT


def source_hashes(root=ROOT):
    """SHA-256 of config.yaml and every Python file in mbe/, code/ and scripts/."""
    paths = [root / "config.yaml"]
    for folder in ("mbe", "code", "scripts"):
        paths.extend(p for p in (root / folder).rglob("*.py") if "__pycache__" not in p.parts)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}
