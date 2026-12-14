"""Paths for the v4 protocol re-run (fold-wise scaling, one-hot classifier input). Writes only inside code/v4/."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
import os
RESULTS = Path(os.environ["COFRS_RESULTS_DIR"]) if os.environ.get("COFRS_RESULTS_DIR") else ROOT / "results"
OUTPUT = ROOT / "output"
RESULTS.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)
(ROOT / "results_new").mkdir(exist_ok=True)


def result_file(name: str) -> Path:
    return RESULTS / name
