"""Step 2: diagnose sensors, zones and coordinates."""
import pandas as pd
from config import DATA

m = pd.read_csv(DATA / "data_metadata.csv")
pd.crosstab(m.sensor_node_id, m.field_zone).to_csv(DATA / "sensor_zone_cross_tab.csv")
rows = []
for col in ["sensor_node_id", "field_zone"]:
    other = "field_zone" if col == "sensor_node_id" else "sensor_node_id"
    for name, g in m.groupby(col):
        rows.append(dict(candidate=col, group=name, n_observations=len(g), **{f"n_{other}": g[other].nunique()},
                         lat_min=g.latitude.min(), lat_max=g.latitude.max(), lat_std=g.latitude.std(),
                         lon_min=g.longitude.min(), lon_max=g.longitude.max(), lon_std=g.longitude.std(),
                         lat_std_ratio_to_global=g.latitude.std() / m.latitude.std(),
                         coordinates_stable=g[["latitude", "longitude"]].drop_duplicates().shape[0] == 1))
d = pd.DataFrame(rows)
d.to_csv(DATA / "spatial_diagnostics.csv", index=False)
s = d[d.candidate == "sensor_node_id"]
(DATA / "spatial_group_decision.md").write_text(f"""# Spatial group decision

## Evidence
- {len(s)} sensor IDs, {s.n_observations.min()} to {s.n_observations.max()} observations each.
- Every sensor appears in {int(s.n_field_zone.min())} to {int(s.n_field_zone.max())} of the 5 zones.
- Within-sensor latitude spread is on average {s.lat_std_ratio_to_global.mean():.3f} times the global spread.
- Coordinates are not constant for any sensor: {not s.coordinates_stable.any()}.
- Bounding boxes of the groups overlap (see spatial_diagnostics.csv).

## Decision
No stable physical site can be identified, so these data **cannot support a claim of generalisation to a new location**.
No artificial group (e.g. rounded coordinates) is created.

Step 11.1 of the workflow asks for GroupKFold by `sensor_node_id` and by `field_zone`, so both are run,
with a restricted interpretation:
- by sensor: generalisation to **unseen sensor identifiers**, not to unseen stations;
- by zone: generalisation to **unseen zone labels** (5 folds = leave one zone out); sensors are shared between train and validation.

Results close to the stratified ones are expected and must not be read as proof of spatial robustness.
""", encoding="utf-8")
print(s[["n_observations", "n_field_zone", "lat_std_ratio_to_global"]].describe().loc[["min", "max"]])
