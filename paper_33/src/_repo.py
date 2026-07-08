"""Bootstrap that lets the ORIGINAL ataupd2425-pam implementation run in this repo.

The upstream code (git submodule ``paper_33/ataupd2425-pam``) was written for a
Windows checkout with hard-coded relative paths such as
``r"data\\Annotations\\Train\\gold_quality\\json_format\\train_gold.json"`` and a
few absolute ``C:\\Users\\...`` paths.  Rather than fork/duplicate the logic, we
import the upstream ``Logic`` module unchanged and rewrite the module-level path
constants to point at this repository's ``data/`` tree (POSIX paths).

``Logic.py`` is import-safe: it only defines constants, functions and classes at
module scope, so importing it has no side effects.  The other upstream scripts
(``main.py``, ``trainModel.py``, ``usemodel.py``, ``relation_extraction_train.py``)
execute work at import time and/or use ``C:\\Users\\...`` paths, so those are
re-driven from the thin wrappers in this directory rather than imported.
"""
import sys
from pathlib import Path

PAPER33_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER33_ROOT.parent
SUBMODULE_DIR = PAPER33_ROOT / "ataupd2425-pam"
DATA_ROOT = REPO_ROOT / "data" / "Annotations"
OUTPUT_DIR = PAPER33_ROOT / "output"
MODELS_DIR = PAPER33_ROOT / "models"

# --- data paths (POSIX, this repo) -----------------------------------------
DEV_PATH = str(DATA_ROOT / "Dev" / "json_format" / "dev.json")
TRAIN_PATHS = {
    "platinum": str(DATA_ROOT / "Train" / "platinum_quality" / "json_format" / "train_platinum.json"),
    "gold":     str(DATA_ROOT / "Train" / "gold_quality" / "json_format" / "train_gold.json"),
    "silver":   str(DATA_ROOT / "Train" / "silver_quality" / "json_format" / "train_silver.json"),
    "bronze":   str(DATA_ROOT / "Train" / "bronze_quality" / "json_format" / "train_bronze.json"),
}
# Upstream Logic.documents_train default = gold + platinum + silver (no dev, no
# bronze).  We keep that exact training set so dev stays a clean held-out split.
TRAIN_TIERS = ["gold", "platinum", "silver"]
TRAIN_DOCS = [TRAIN_PATHS[t] for t in TRAIN_TIERS]


def load_logic():
    """Import the upstream Logic module and repoint its path constants."""
    if str(SUBMODULE_DIR) not in sys.path:
        sys.path.insert(0, str(SUBMODULE_DIR))
    import Logic  # noqa: E402  (upstream module, imported after sys.path edit)

    # Rewrite the Windows path constants to this repo's POSIX paths.
    Logic.documents_dev = [DEV_PATH]
    Logic.documents_train = list(TRAIN_DOCS)
    return Logic
