"""Where things live.

Values come from the environment that lab.ps1 sets, with fallbacks so the
module also imports in a plain interpreter.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# LAB: this project folder (synced to OneDrive). Code, notes, small results.
LAB_ROOT = Path(os.environ.get("LAB_ROOT", Path(__file__).resolve().parents[2]))

# DATA: non-synced folder. Python, packages, models, caches, big tensors.
LAB_DATA = Path(os.environ.get("LAB_DATA", Path.home() / "mi-lab-data"))

RUNS_DIR = LAB_ROOT / "runs"
STIMULI_DIR = LAB_ROOT / "data" / "stimuli"
ACTIVATIONS_DIR = LAB_DATA / "activations"
HF_HOME = Path(os.environ.get("HF_HOME", LAB_DATA / "hf"))


def redact(value: object) -> str:
    """Replace machine-specific locations with placeholders, for anything written to tracked files."""
    text = str(value)
    for location, token in ((LAB_ROOT, "<LAB_ROOT>"), (LAB_DATA, "<LAB_DATA>"), (Path.home(), "<HOME>")):
        text = re.sub(re.escape(str(location)), lambda _: token, text, flags=re.IGNORECASE)
    return text


def is_inside_onedrive(path: Path) -> bool:
    """True if `path` sits under the user's OneDrive folder."""
    onedrive = os.environ.get("OneDrive")
    p = str(path.resolve()).lower()
    if onedrive and p.startswith(str(Path(onedrive).resolve()).lower()):
        return True
    return "\\onedrive" in p


def assert_heavy_path(path: Path) -> Path:
    """Guard for anything large: refuse paths inside OneDrive."""
    if is_inside_onedrive(path):
        raise RuntimeError(f"Refusing to write heavy data inside OneDrive: {path}")
    return path
