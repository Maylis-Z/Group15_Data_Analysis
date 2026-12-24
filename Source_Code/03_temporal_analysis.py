"""Steps 1, 3 and 4: time axis, temporal dependencies, lead-lag.
Step 1 uses all rows. Steps 3 (tests) and 4 use only the rows before the final test period,
so that later feature choices never depend on the test data (the drift plot is descriptive)."""
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss
from config import DATA, FIGURES

TEST_FRACTION, GAP = 0.15, 48
VARS = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct",
        "soil_temperature_c", "solar_radiation_w_m2", "rainfall_mm"]
TARGET = "environmental_condition"
FIGURES.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA / "data_clean.csv", parse_dates=["timestamp"])
dev = df.iloc[:len(df) - int(len(df) * TEST_FRACTION) - GAP]
rows = []
def add(step, variable, measure, value, note=""):
    rows.append(dict(step=step, variable=variable, measure=measure, value=value, interpretation=note))

# ---- Step 1: time axis
ts = df.timestamp
diff = ts.diff().dropna().dt.total_seconds() / 60
expected = pd.date_range(ts.min(), ts.max(), freq="30min")
for k, v in {"count": len(ts), "min": ts.min(), "max": ts.max(), "duplicates": ts.duplicated().sum(),
             "chronological": ts.is_monotonic_increasing, "median_interval_min": diff.median(),
             "irregular_intervals": (diff != 30).sum(),
             "missing_timestamps": len(expected.difference(ts))}.items():
    add(1, "timestamp", k, v)
daily = df.set_index("timestamp").resample("D").size()
add(1, "timestamp", "days_with_fewer_than_48_rows", int((daily < 48).sum()), "first/last day or sparse periods")
fig, ax = plt.subplots(2, 1, figsize=(11, 6))
ax[0].plot(ts.iloc[1:], diff, lw=.8); ax[0].set_title("Interval between consecutive observations (min)")
ax[1].plot(daily.index, daily.values, lw=.8); ax[1].set_title("Observations per day")
plt.tight_layout(); plt.savefig(FIGURES / "timestamp_checks.png", dpi=150); plt.close()

# ---- Step 3: dependencies and cycles
fig, ax = plt.subplots(len(VARS), 2, figsize=(12, 2.4 * len(VARS)))
for i, v in enumerate(VARS):
    x = dev[v]
    plot_acf(x, lags=96, ax=ax[i, 0], title=f"ACF {v}")
    plot_pacf(x, lags=96, ax=ax[i, 1], title=f"PACF {v}", method="ywm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = adfuller(x, maxlag=96, autolag="AIC"); k = kpss(x, regression="c", nlags="auto")
    add(3, v, "ADF_pvalue", a[1], "rejects unit root" if a[1] < .05 else "unit root not rejected")
    add(3, v, "ADF_selected_lag", a[2])
    add(3, v, "KPSS_pvalue", k[1], "rejects level stationarity" if k[1] < .05 else "level stationarity not rejected")
    lb = acorr_ljungbox(x, lags=[1, 48, 96])
    for lag, r in lb.iterrows():
        add(3, v, f"LjungBox_pvalue_lag{lag}", r.lb_pvalue,
            "autocorrelation present" if r.lb_pvalue < .05 else "no evidence of autocorrelation")
    add(3, v, "ACF_lag1", x.autocorr(1)); add(3, v, "ACF_lag48_24h", x.autocorr(48))
plt.tight_layout(); plt.savefig(FIGURES / "acf_pacf.png", dpi=110); plt.close()

hour = dev.timestamp.dt.hour
fig, ax = plt.subplots(3, 2, figsize=(12, 9))
for a, v in zip(ax.ravel(), VARS):
    g = dev.groupby(hour)[v]
    a.plot(g.mean()); a.fill_between(g.mean().index, g.quantile(.25), g.quantile(.75), alpha=.2)
    a.set_title(f"{v} by hour (mean, IQR)")
    add(3, v, "variance_share_explained_by_hour", g.transform("mean").var() / dev[v].var())
plt.tight_layout(); plt.savefig(FIGURES / "seasonality_mesure.png", dpi=130); plt.close()

fig, ax = plt.subplots(2, 1, figsize=(11, 7))
hour_counts = df.timestamp.dt.hour.value_counts().sort_index()
ax[0].bar(hour_counts.index, hour_counts.values); ax[0].set_title("Observations per hour")
pd.crosstab(hour, dev[TARGET], normalize="index").plot.bar(stacked=True, ax=ax[1], legend=True)
ax[1].set_title("Class share by hour (pre-test rows)"); ax[1].legend(fontsize=7, ncol=5)
plt.tight_layout(); plt.savefig(FIGURES / "date_per_hour.png", dpi=140); plt.close()

share = pd.crosstab(df.timestamp.dt.to_period("M"), df[TARGET], normalize="index")
ax = share.plot(figsize=(11, 5), marker="o"); ax.set_title("Class share per month (November is partial)")
plt.tight_layout(); plt.savefig(FIGURES / "target_drift_mesure.png", dpi=140); plt.close()
for c in share:
    add(3, c, "monthly_share_min", share[c].min()); add(3, c, "monthly_share_max", share[c].max())
pd.DataFrame(rows).to_csv(DATA / "Exploratory_temporal.csv", index=False)

# ---- Step 4: relationships and lead-lag (+/- 12 steps = +/- 6 h)
pairs = [("solar_radiation_w_m2", "air_temperature_c"), ("air_temperature_c", "soil_temperature_c"),
         ("air_temperature_c", "relative_humidity_pct"), ("rainfall_mm", "soil_moisture_pct"),
         ("rainfall_mm", "relative_humidity_pct"), ("relative_humidity_pct", "leaf_wetness_pct"),
         ("solar_radiation_w_m2", "evapotranspiration_mm")]
out = []
fig, ax = plt.subplots(4, 2, figsize=(12, 11))
for a, (x, y) in zip(ax.ravel(), pairs):
    cc = {L: dev[x].shift(L).corr(dev[y]) for L in range(-12, 13)}
    best = max(cc, key=lambda L: abs(cc[L]))
    for L, c in cc.items():
        out.append(dict(x=x, y=y, lag_steps=L, lag_hours=L / 2, correlation=c, selected=L == best,
                        direction="FUTURE x (not usable)" if L < 0 else ("same time" if L == 0 else "past x"),
                        interpretation=("weak at every lag" if abs(cc[best]) < .1 else
                                        f"strongest at lag {best} steps")))
    a.stem(list(cc), list(cc.values())); a.set_title(f"{x} -> {y}", fontsize=9)
    a.axvspan(-12.5, -.5, alpha=.08, color="red")
ax.ravel()[-1].axis("off")
plt.tight_layout(); plt.savefig(FIGURES / "lead_lag_plot.png", dpi=120); plt.close()
ll = pd.DataFrame(out); ll.to_csv(DATA / "lead_lag_analysis.csv", index=False)
dev.select_dtypes("number").drop(columns="row_id").corr().to_csv(DATA / "correlations_pre_test.csv")

r = pd.DataFrame(rows)
print(r[r.step == 1][["measure", "value"]].to_string(index=False))
print(r[(r.step == 3) & r.variable.isin(VARS)].pivot(index="variable", columns="measure", values="value").T.to_string())
print(r[r.measure.str.startswith("monthly")][["variable", "measure", "value"]].to_string(index=False))
print(ll[ll.selected][["x", "y", "lag_steps", "correlation"]].to_string(index=False))

# ---- Step 4b: lead-lag between sensor variables and the target (one 0/1 indicator per class, pre-test rows)
classes = sorted(dev[TARGET].unique())
tl = []
fig, ax = plt.subplots(len(classes), 1, figsize=(10, 2.3 * len(classes)), sharex=True, squeeze=False)
for a, c in zip(ax.ravel(), classes):
    flag = (dev[TARGET] == c).astype(float)
    for v in VARS:
        cc = {L: dev[v].shift(L).corr(flag) for L in range(-12, 13)}
        best = max(cc, key=lambda L: abs(cc[L]))
        a.plot(list(cc), list(cc.values()), label=v)
        for L, val in cc.items():
            tl.append(dict(x=v, y=f"target={c}", lag_steps=L, lag_hours=L / 2, correlation=val,
                           selected=L == best,
                           direction="FUTURE x (not usable)" if L < 0 else ("same time" if L == 0 else "past x"),
                           interpretation=("weak at every lag" if abs(cc[best]) < .1
                                           else f"strongest at lag {best} steps")))
    a.axvspan(-12, -.5, alpha=.08, color="red")
    a.set_title(f"variables -> {c}", fontsize=9)
ax[0, 0].legend(fontsize=6, ncol=3)
ax[-1, 0].set_xlabel("lag (30-min steps); negative = future value (not usable)")
plt.tight_layout(); plt.savefig(FIGURES / "lead_lag_target_plot.png", dpi=120); plt.close()
tl = pd.DataFrame(tl); tl.to_csv(DATA / "lead_lag_target.csv", index=False)
print(tl[tl.selected][["x", "y", "lag_steps", "correlation"]].to_string(index=False))

# ---- Decision gate: is temporal validation feasible and needed?
acf = r[r.measure.isin(["ACF_lag1", "ACF_lag48_24h"])].pivot(index="variable", columns="measure", values="value")
irregular = int((diff != 30).sum())
feasible = bool(ts.is_monotonic_increasing and irregular == 0 and not ts.duplicated().any())
(DATA / "temporal_cv_decision.md").write_text(f"""# Temporal validation decision

## Evidence
- Chronological order: {ts.is_monotonic_increasing}; irregular intervals: {irregular}; duplicated timestamps: {int(ts.duplicated().sum())}.
- Time range: {ts.min()} to {ts.max()}.
- Autocorrelation on the pre-test rows:

{chr(10).join(f"  - {v}: lag 1 = {row.ACF_lag1:.3f}, lag 48 (24 h) = {row.ACF_lag48_24h:.3f}" for v, row in acf.iterrows())}

## Decision
Temporal cross-validation is **{'feasible' if feasible else 'NOT feasible without fixing the time axis'}**.
It is used because the intended scenario includes classifying later observations from earlier ones:
TimeSeriesSplit, 5 folds, expanding window, 48-row gap (24 h).
The stratified results are kept as a random-validation reference, not as a forecast of future performance.
""", encoding="utf-8")

# ---- Step 3: variables over time (daily mean and range)
fig, ax = plt.subplots(len(VARS), 1, figsize=(11, 2.1 * len(VARS)), sharex=True)
day = df.set_index("timestamp")[VARS].resample("D")
lo, mid, hi = day.min(), day.mean(), day.max()
for a, v in zip(ax, VARS):
    a.plot(mid.index, mid[v], lw=.9); a.fill_between(mid.index, lo[v], hi[v], alpha=.2); a.set_title(v, fontsize=9)
plt.tight_layout(); plt.savefig(FIGURES / "variables_over_time.png", dpi=130); plt.close()