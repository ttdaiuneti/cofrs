"""Shared paths for the COFRS reproduction repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "output"

RESULTS.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)


def result_file(name: str) -> Path:
    return RESULTS / name
