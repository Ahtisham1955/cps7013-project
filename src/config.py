"""Shared paths and settings for the local Ames Housing investigation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "ames_housing.csv"
CLEAN_DATA = ROOT / "data" / "processed" / "ames_housing_clean.csv"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
INTERACTIVE = ROOT / "outputs" / "interactive"
REPORT = ROOT / "report"

for directory in (CLEAN_DATA.parent, FIGURES, TABLES, INTERACTIVE, REPORT):
    directory.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05          # significance level used throughout
RANDOM_SEED = 42      # set this wherever randomness is used
BOOTSTRAP_REPETITIONS = 1000
