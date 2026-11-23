"""Shared paths for the COFRS reproduction repository."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# COFRS_RESULTS_DIR lets a re-run write to a separate directory without
# clobbering the trusted shipped result JSONs (used as the table source of truth).
RESULTS = Path(os.environ.get("COFRS_RESULTS_DIR", ROOT / "results"))
OUTPUT = ROOT / "output"

RESULTS.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)


def result_file(name: str) -> Path:
    return RESULTS / name
