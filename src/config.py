r"""Shared paths and settings for the mule detection pipeline.

All scripts assume they are run from the repo root, e.g.
    python src\\prepare_data.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"              # raw IBM AML csv files live here
PROC_DIR = DATA_DIR / "processed"     # cached, compact versions + graph snapshots
OUT_DIR = ROOT / "outputs"            # models, metrics, SHAP plots, scores

DEFAULT_DATASET = "HI-Small"

# Time split by transaction count (not wall-clock): the first 60% of transactions
# are the train window, the next 20% validation, the last 20% test.
SPLIT_QUANTILES = (0.6, 0.8)

SEED = 42

PAYMENT_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]


def ensure_dirs():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
