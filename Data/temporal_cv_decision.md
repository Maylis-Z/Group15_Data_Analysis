# Temporal validation decision

## Evidence
- Chronological order: True; irregular intervals: 0; duplicated timestamps: 0.
- Time range: 2024-01-01 00:00:00 to 2024-11-08 11:30:00.
- Autocorrelation on the pre-test rows:

  - air_temperature_c: lag 1 = 0.840, lag 48 (24 h) = 0.850
  - rainfall_mm: lag 1 = 0.001, lag 48 (24 h) = -0.000
  - relative_humidity_pct: lag 1 = 0.685, lag 48 (24 h) = 0.695
  - soil_moisture_pct: lag 1 = -0.004, lag 48 (24 h) = 0.011
  - soil_temperature_c: lag 1 = 0.780, lag 48 (24 h) = 0.788
  - solar_radiation_w_m2: lag 1 = 0.922, lag 48 (24 h) = 0.947

## Decision
Temporal cross-validation is **feasible**.
It is used because the intended scenario includes classifying later observations from earlier ones:
TimeSeriesSplit, 5 folds, expanding window, 48-row gap (24 h).
The stratified results are kept as a random-validation reference, not as a forecast of future performance.
