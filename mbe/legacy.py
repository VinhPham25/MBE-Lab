"""The only link from mbe to the older code in code/ and scripts/."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def enable():
    """Make the older modules importable. They import each other by bare file name."""
    for folder in (ROOT / "code", ROOT / "scripts"):
        if not folder.is_dir():
            raise RuntimeError(f"Missing folder: {folder}")
        if str(folder) not in sys.path:
            sys.path.append(str(folder))


def config(path=None):
    """Load config.yaml, and stop if the TE settings are missing.

    Some older modules fall back to built-in defaults without saying so.
    """
    path = Path(path) if path else ROOT / "config.yaml"
    loaded = yaml.safe_load(path.read_text())
    if not loaded or not loaded.get("stage_e_transfer_entropy"):
        raise RuntimeError(f"{path} has no stage_e_transfer_entropy settings")
    return loaded
