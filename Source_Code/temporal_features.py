"""Step 10: past-only features. Lags and rolling means are computed within each sensor series."""
import json
import numpy as np
import pandas as pd
from config import DATA

SOURCES = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct", "soil_temperature_c",
           "solar_radiation_w_m2", "wind_speed_m_s", "rainfall_mm"]
RESTRICTED = ["soil_moisture_pct", "relative_humidity_pct", "air_temperature_c"]

def build(df):
    """df: row_id, timestamp, sensor_node_id and SOURCES, in chronological order."""
    hour = df.timestamp.dt.hour + df.timestamp.dt.minute / 60
    out = {"row_id": df.row_id, "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24)}
    g = df.groupby("sensor_node_id", sort=False)
    for c in SOURCES:
        out[f"{c}_lag1"] = g[c].shift(1)
        out[f"{c}_lag2"] = g[c].shift(2)
        out[f"{c}_roll3"] = g[c].transform(lambda s: s.shift(1).rolling(3).mean())
    return pd.DataFrame(out)

def columns(feature_set, all_columns):
    cols = [c for c in all_columns if c != "row_id"]
    if feature_set == "leakage_controlled":
        cols = [c for c in cols if not c.startswith(tuple(RESTRICTED))]
    return cols

if __name__ == "__main__":
    df = pd.read_csv(DATA / "data_clean.csv", parse_dates=["timestamp"]).merge(
        pd.read_csv(DATA / "data_metadata.csv")[["row_id", "sensor_node_id"]], on="row_id")
    f = build(df)
    # no-future check: features of the first 9000 rows are unchanged when later rows do not exist
    pd.testing.assert_frame_equal(build(df.iloc[:9000]), f.iloc[:9000])
    f.to_csv(DATA / "temporal_features.csv", index=False, float_format="%.6g")
    (DATA / "temporal_feature_manifest.json").write_text(json.dumps(dict(
        source_columns=SOURCES, grouping="sensor_node_id", direction="past only",
        formulas={"hour_sin": "sin(2*pi*hour/24)", "hour_cos": "cos(2*pi*hour/24)", "lag1": "previous reading of the same sensor",
                  "lag2": "two readings earlier, same sensor", "roll3": "mean of the 3 previous readings, same sensor"},
        boundary_handling="rows without history are NaN; median imputation fitted on training rows of each fold",
        availability="all past sensor measurements (never labels) are available at prediction time, across fold boundaries",
        note="a sensor reports about every 15 h, so lag1 is not 30 minutes",
        excluded_in_leakage_controlled=[c for c in f.columns if c.startswith(tuple(RESTRICTED))]), indent=2), encoding="utf-8")
    print(f.shape, "no-future check passed")
