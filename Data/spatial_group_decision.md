# Spatial group decision

## Evidence
- 30 sensor IDs, 453 to 553 observations each.
- Every sensor appears in 5 to 5 of the 5 zones.
- Within-sensor latitude spread is on average 0.999 times the global spread.
- Coordinates are not constant for any sensor: True.
- Bounding boxes of the groups overlap (see spatial_diagnostics.csv).

## Decision
No stable physical site can be identified, so these data **cannot support a claim of generalisation to a new location**.
No artificial group (e.g. rounded coordinates) is created.

Step 11.1 of the workflow asks for GroupKFold by `sensor_node_id` and by `field_zone`, so both are run,
with a restricted interpretation:
- by sensor: generalisation to **unseen sensor identifiers**, not to unseen stations;
- by zone: generalisation to **unseen zone labels** (5 folds = leave one zone out); sensors are shared between train and validation.

Results close to the stratified ones are expected and must not be read as proof of spatial robustness.
