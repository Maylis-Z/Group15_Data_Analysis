"""
01_inspect_clean.py  -  Phase 1: inspect the raw dataset and build the shared clean dataset.

Reads  : Data/raw/precision_agriculture_dataset.csv   (never modified)
Writes : Data/data_clean.csv, Data/data_metadata.csv, Data/cleaning_decisions.csv,
         Data/data_quality_report.csv, Data/dataset_manifest.json

Only documented, deterministic (fixed) rules are applied here. Nothing is learned from the data:
no imputation, scaling, clipping, feature selection or resampling. Those happen later, inside each CV fold.
"""
import hashlib
import json
import platform

import numpy as np
import pandas as pd

from config import DATA, RAW, SEED

SCRIPT_VERSION = "1.0"
TARGET = "environmental_condition"
TIME_COL = "timestamp"
EXPECTED_STEP = pd.Timedelta(minutes=30)

# Columns that go to data_metadata.csv (audit / spatial analysis), not to the predictors
METADATA_COLS = ["sensor_node_id", "field_zone", "latitude", "longitude"]
# Columns that reveal the target (evidence is computed below)
LEAKAGE_COLS = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]

# Variables kept for now but under review: the target looks defined by thresholds on them (see section 5b)
REVIEW_COLS = ["soil_moisture_pct", "relative_humidity_pct", "air_temperature_c"]

PCT_COLS = ["relative_humidity_pct", "soil_moisture_pct", "leaf_wetness_pct", "battery_level_pct"]
NON_NEGATIVE_COLS = ["solar_radiation_w_m2", "light_intensity_lux", "wind_speed_m_s", "rainfall_mm",
                     "evapotranspiration_mm", "co2_ppm", "atmospheric_pressure_hpa"]


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ 1. load (raw file is never touched)
DATA.mkdir(exist_ok=True)
df = pd.read_csv(RAW)
raw_columns = list(df.columns)
for col in [TARGET, TIME_COL, *METADATA_COLS, *LEAKAGE_COLS]:
    assert col in df.columns, f"Expected column missing from raw file: {col}"
print(f"Loaded {RAW.name}: {df.shape[0]} rows x {df.shape[1]} columns")

# ------------------------------------------------------------------ 2. permanent row_id (before any sorting/filtering)
df.insert(0, "row_id", range(len(df)))

# ------------------------------------------------------------------ 3. timestamp checks
ts = pd.to_datetime(df[TIME_COL], errors="coerce")
steps = ts.diff().dropna()
is_sorted = bool(ts.is_monotonic_increasing)
share_30min = float((steps == EXPECTED_STEP).mean())
n_unparsable = int(ts.isna().sum())
n_dup_ts = int(ts.duplicated().sum())
n_full_dup = int(df.drop(columns="row_id").duplicated().sum())

# ------------------------------------------------------------------ 4. data quality report (long format)
quality = []


def add(level, item, check, result):
    quality.append({"level": level, "item": item, "check": check, "result": result})


for c in raw_columns:
    add("column", c, "dtype", str(df[c].dtype))
    add("column", c, "n_missing", int(df[c].isna().sum()))
    add("column", c, "pct_missing", round(float(df[c].isna().mean() * 100), 3))
    add("column", c, "n_unique", int(df[c].nunique()))

add("dataset", "all", "n_rows", len(df))
add("dataset", "all", "n_columns", len(raw_columns))
add("dataset", "all", "n_fully_duplicated_rows", n_full_dup)
add("dataset", "timestamp", "n_unparsable", n_unparsable)
add("dataset", "timestamp", "n_duplicated_timestamps", n_dup_ts)
add("dataset", "timestamp", "is_chronologically_sorted", is_sorted)
add("dataset", "timestamp", "t_min", str(ts.min()))
add("dataset", "timestamp", "t_max", str(ts.max()))
add("dataset", "timestamp", "median_step", str(steps.median()))
add("dataset", "timestamp", "share_of_steps_equal_30min", round(share_30min, 6))
add("dataset", "timestamp", "n_steps_not_30min", int((steps != EXPECTED_STEP).sum()))

invalid_total = 0
for c in PCT_COLS:
    n = int(((df[c] < 0) | (df[c] > 100)).sum())
    invalid_total += n
    add("invalid_values", c, "outside_0_100", n)
for c in NON_NEGATIVE_COLS:
    n = int((df[c] < 0).sum())
    invalid_total += n
    add("invalid_values", c, "negative_values", n)
n = int(((df["soil_ph"] < 0) | (df["soil_ph"] > 14)).sum())
invalid_total += n
add("invalid_values", "soil_ph", "outside_0_14", n)
n = int(((df["wind_direction_deg"] < 0) | (df["wind_direction_deg"] > 360)).sum())
invalid_total += n
add("invalid_values", "wind_direction_deg", "outside_0_360", n)

pd.DataFrame(quality).to_csv(DATA / "data_quality_report.csv", index=False)

# ------------------------------------------------------------------ 5. leakage evidence (computed, not assumed)
is_on = df["irrigation_status"].eq("On")
is_dry = df[TARGET].eq("Dry_Stress")
perfect_match = bool((is_on == is_dry).all())
amount_zero_when_off = bool((df.loc[~is_on, "irrigation_amount_l"] == 0).all())
flow_zero_when_off = bool((df.loc[~is_on, "water_flow_rate_l_min"] == 0).all())
leak_evidence = (f"irrigation_status=='On' in {int(is_on.sum())} rows; Dry_Stress in {int(is_dry.sum())} rows; "
                 f"identical row by row: {perfect_match}; amount==0 whenever Off: {amount_zero_when_off}; "
                 f"flow==0 whenever Off: {flow_zero_when_off}")
if not perfect_match:
    print("WARNING: irrigation_status no longer matches Dry_Stress exactly. Re-check the leakage decision.")

# ------------------------------------------------------------------ 5b. is the target defined by thresholds on a few inputs?
# This rule was reconstructed by looking at the data. It is evidence for the report, not an official specification.
m, h, t = df["soil_moisture_pct"], df["relative_humidity_pct"], df["air_temperature_c"]
is_optimal = (m > 35) & (m <= 70) & (h >= 45) & (h < 80) & (t >= 20) & (t <= 32)
rule_pred = np.select([m <= 35, h > 85, t > 34, is_optimal],
                      ["Dry_Stress", "High_Humidity", "Heat_Stress", "Optimal"], default="Adverse")
rule_errors = int((rule_pred != df[TARGET]).sum())
rule_acc = 1 - rule_errors / len(df)
rule_text = ("Dry_Stress: moisture<=35; High_Humidity: humidity>85; Heat_Stress: temperature>34; "
             "Optimal: moisture 35-70, humidity 45-80, temperature 20-32; Adverse otherwise")
print(f"Target-rule check: threshold rule on {REVIEW_COLS} reproduces the target for {rule_acc:.4%} of rows "
      f"({rule_errors} mismatches)")

# ------------------------------------------------------------------ 6. build outputs
predictors = [c for c in raw_columns if c not in {TARGET, TIME_COL, *METADATA_COLS, *LEAKAGE_COLS}]
clean = df[["row_id", TIME_COL, TARGET] + predictors]          # original row order, original values
metadata = df[["row_id"] + METADATA_COLS]

clean.to_csv(DATA / "data_clean.csv", index=False)
metadata.to_csv(DATA / "data_metadata.csv", index=False)

# ------------------------------------------------------------------ 7. cleaning decisions
decisions = [
    ("row_id", "added", "Permanent identifier so every split, prediction and feature can be traced to a raw row.",
     f"row_id = position in the raw file, 0..{len(df) - 1}; never changed after sorting or filtering", "fixed"),
    ("timestamp", "kept, order checked (no sorting, no resampling)",
     "Needed for temporal analysis and temporal CV; no artificial rows are created.",
     f"sorted={is_sorted}; unparsable={n_unparsable}; duplicates={n_dup_ts}; share of 30-min steps={share_30min:.4f}", "fixed"),
    ("duplicate rows", "none removed", "Checked on all columns and on timestamp.",
     f"fully duplicated rows={n_full_dup}; duplicated timestamps={n_dup_ts}", "fixed"),
    ("missing values", "none handled here", "Any imputation learns values from data, so it is done inside each CV fold.",
     f"missing cells in raw file={int(df[raw_columns].isna().sum().sum())}", "fixed"),
    ("irrigation_status", "dropped (target leakage)",
     "Reveals the target: irrigation is On exactly when the class is Dry_Stress.", leak_evidence, "fixed"),
    ("irrigation_amount_l", "dropped (target leakage)",
     "Zero whenever irrigation is Off, so it encodes irrigation_status and therefore the target.", leak_evidence, "fixed"),
    ("water_flow_rate_l_min", "dropped (target leakage)",
     "Zero whenever irrigation is Off, so it encodes irrigation_status and therefore the target.", leak_evidence, "fixed"),
    ("sensor_node_id, field_zone, latitude, longitude", "moved to data_metadata.csv, not used as predictors by default",
     "Audit / spatial metadata. Using sensor identity as a feature is a separate decision from validating on unseen sensors.",
     "see spatial_diagnostics.csv and spatial_group_decision.md", "fixed"),
    ("soil_moisture_pct, relative_humidity_pct, air_temperature_c", "kept in data_clean.csv; evaluated in TWO experiments (full vs leakage-controlled)",
     "The target seems to be defined by thresholds on these three real measurements (potential target leakage). "
     "Instructor decision: evaluate both versions with the same CV and metrics, report the performance drop without "
     "treating it as a failure, and keep the three irrigation columns excluded from both experiments.",
     f"threshold rule ({rule_text}) reproduces the target for {rule_acc:.4%} of rows ({rule_errors} mismatches out of {len(df)})",
     "fixed"),
    ("battery_level_pct, signal_strength_dbm, sensor_status", "kept as predictors",
     "Sensor diagnostics available at prediction time; may carry little signal (review in feature analysis).",
     "no leakage evidence found in this check", "fixed"),
    ("outliers / extreme values", "none removed or clipped",
     "Extremes may be genuine events; thresholds are learned on training folds only.",
     f"physically invalid values found by range checks: {invalid_total}", "learned (later, in folds)"),
]
pd.DataFrame(decisions, columns=["rule", "action", "reason", "evidence", "rule_type"]).to_csv(
    DATA / "cleaning_decisions.csv", index=False)

# ------------------------------------------------------------------ 8. manifest
import numpy, sklearn  # noqa: E402  (versions only)

manifest = {
    "source_file": RAW.name,
    "source_sha256": sha256(RAW),
    "n_rows_raw": int(len(df)),
    "n_columns_raw": len(raw_columns),
    "n_rows_clean": int(len(clean)),
    "n_columns_clean": int(clean.shape[1]),
    "target": TARGET,
    "target_classes": sorted(df[TARGET].unique().tolist()),
    "row_id_definition": "0-based position of the row in the raw file, assigned before any sorting or filtering",
    "timestamp_column": TIME_COL,
    "timestamp_frequency": "30min (verified)" if share_30min == 1.0 else f"30min for {share_30min:.4f} of steps",
    "clean_columns": list(clean.columns),
    "predictor_columns": predictors,
    "metadata_columns": METADATA_COLS,
    "dropped_columns_leakage": LEAKAGE_COLS,
    "variables_under_review": REVIEW_COLS,
    "feature_sets": {
        "full": predictors,
        "leakage_controlled": [c for c in predictors if c not in REVIEW_COLS],
    },
    "target_rule_accuracy": round(rule_acc, 6),
    "random_seed": SEED,
    "script": f"01_inspect_clean.py v{SCRIPT_VERSION}",
    "python": platform.python_version(),
    "pandas": pd.__version__,
    "numpy": numpy.__version__,
    "scikit_learn": sklearn.__version__,
}
with open(DATA / "dataset_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

# ------------------------------------------------------------------ 8b. dataset audit (source, license, units)
SOURCE_URL = "https://www.kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset"
LICENSE = "CC0: Public Domain"
UNITS = {"_c": "degrees Celsius", "_pct": "%", "_w_m2": "W/m2", "_lux": "lux", "_m_s": "m/s", "_mm": "mm",
         "_ppm": "ppm", "_hpa": "hPa", "_ds_m": "dS/m", "_mg_kg": "mg/kg", "_deg": "degrees",
         "_dbm": "dBm", "_l_min": "L/min", "_l": "L"}


def unit_of(col):
    for suffix in sorted(UNITS, key=len, reverse=True):
        if col.endswith(suffix):
            return UNITS[suffix]
    return "no unit / not stated in column name"


pd.DataFrame([dict(column=c, unit=unit_of(c), unit_basis="inferred from column name",
                   n_missing=int(df[c].isna().sum()), source=SOURCE_URL, license=LICENSE)
              for c in raw_columns]).to_csv(DATA / "dataset_audit.csv", index=False)

# ------------------------------------------------------------------ 9. summary
print(f"\nTimestamps: sorted={is_sorted}, 30-min steps={share_30min:.4f}, duplicates={n_dup_ts}")
print(f"Duplicated rows: {n_full_dup} | Invalid values: {invalid_total}")
print(f"Leakage check: {leak_evidence}")
print(f"\ndata_clean.csv    : {clean.shape[0]} rows x {clean.shape[1]} columns "
      f"({len(predictors)} predictors + row_id, timestamp, target)")
print(f"data_metadata.csv : {metadata.shape[0]} rows x {metadata.shape[1]} columns")
print("\nTarget distribution:")
print(df[TARGET].value_counts().to_string())
print(f"\nFiles written to {DATA}")