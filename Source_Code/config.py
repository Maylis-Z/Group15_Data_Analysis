from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Data" / "raw" / "precision_agriculture_dataset.csv"
DATA = ROOT / "Data"
TABLES = ROOT / "Results" / "Tables"
FIGURES = ROOT / "Results" / "Figures"