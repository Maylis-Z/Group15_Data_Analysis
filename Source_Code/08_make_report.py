"""Builds Report/Group15_Report.pdf from the generated CSV files and figures."""
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from config import ROOT, DATA, TABLES, FIGURES

S = getSampleStyleSheet()
story, nf, nt = [], [0], [0]
H = lambda t: story.append(Paragraph(t, S["Heading2"]))
P = lambda t: story.extend([Paragraph(t, S["BodyText"]), Spacer(1, 4)])
def fig(name, caption, maxh=420):
    w, h = PILImage.open(FIGURES / name).size
    s = min(480 / w, maxh / h); nf[0] += 1
    story.extend([Image(str(FIGURES / name), w * s, h * s), Paragraph(f"<i>Figure {nf[0]}. {caption}</i>", S["BodyText"]), Spacer(1, 6)])
def tab(rows, caption):
    nt[0] += 1
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("FONTSIZE", (0, 0), (-1, -1), 7.5)]))
    story.extend([Paragraph(f"<i>Table {nt[0]}. {caption}</i>", S["BodyText"]), t, Spacer(1, 8)])

a = pd.read_csv(TABLES / "compare_cv_results.csv")
best = pd.read_csv(TABLES / "best_configurations.csv")
ORDER = ["stratified", "temporal", "group_sensor", "group_zone"]

story.append(Paragraph("Group 15 - Precision Agriculture: exploration, cleaning and cross-validation (Part 1)", S["Title"]))
H("1. Dataset and cleaning")
P("15,000 rows, 32 columns, one reading every 30 minutes from 2024-01-01 00:00 to 2024-11-08 11:30. No missing values, duplicates or invalid values. "
  "Target: environmental_condition (5 classes). A permanent row_id identifies every raw row. Three irrigation columns were removed because they reveal the target "
  "(irrigation is On exactly for Dry_Stress). Sensor, zone and coordinates are kept as metadata. No value was modified.")
c = pd.read_csv(DATA / "class_distribution.csv")
tab([list(c.columns)] + c.values.tolist(), "Class distribution (all rows).")
fig("class_distribution.png", "Class distribution.", 220)
fig("correlation_heatmap.png", "Correlation between numeric variables.", 380)
P("A threshold rule on soil moisture, relative humidity and air temperature, reconstructed from the data, reproduces the target for all rows except 6. "
  "Following the instructor's decision, every experiment is run twice: <b>full</b> (23 predictors) and <b>leakage_controlled</b> (20 predictors, without these three). "
  "The second set still contains proxies (evapotranspiration, soil temperature).")

P("Further exploration: distributions and outliers (Figures 3-5) and projections (Figures 6-8). Outliers are kept. Classes overlap in PCA and t-SNE projections.")
for n, cap in [("hist_numeric.png", "Histograms."), ("boxplots_numeric.png", "Boxplots."), ("categorical_barplots.png", "Categorical variables."),
               ("pca_variance.png", "PCA explained variance."), ("pca_scatter.png", "PCA projection."), ("tsne_scatter.png", "t-SNE projection.")]:
    fig(n, cap, 260)
H("2. Temporal analysis (Steps 1, 3, 4)")
P("The time axis is chronological and regular: no duplicate, gap or irregular interval. Tests and lag analysis use only the rows before the final test period. "
  "Air temperature, humidity, soil temperature and solar radiation show a clear daily cycle (hour of day explains about 70 to 95% of their variance), which justifies hour_sin and hour_cos. "
  "Soil moisture and rainfall show neither autocorrelation nor a daily cycle. ADF rejects a unit root and KPSS does not reject level stationarity for the six tested variables; "
  "this does not prove that the future will behave like the past. Monthly class shares vary by a few points only: no strong target drift is visible.")
fig("timestamp_checks.png", "Intervals and daily observation counts.", 250)
fig("variables_over_time.png", "Daily mean and min-max range of the main variables over time.", 520)
P("The variables over time, their autocorrelation, hourly profiles and class shares are shown in the next figures.")
fig("acf_pacf.png", "ACF and PACF.", 620)
fig("seasonality_mesure.png", "Hourly profiles.", 340)
fig("date_per_hour.png", "Observations and class share per hour.", 290)
fig("target_drift_mesure.png", "Class share per month.", 220)
P("Within a window of +/- 6 hours, the strong relationships are all strongest at lag 0; rainfall and humidity are weakly related at every lag. "
  "No future-directed lag is used. The window cannot be examined per sensor, since a sensor reports about every 15 hours.")
fig("lead_lag_plot.png", "Cross-correlations; the shaded side uses future values of x.", 420)

H("3. Sensors and spatial groups (Step 2)")
P("30 sensors, 453 to 553 readings each. Every sensor appears in all 5 zones and its coordinates vary as much as the whole dataset. No stable physical site exists. "
  "GroupKFold by sensor_node_id and by field_zone is run because Step 11 requires it, but it only measures generalisation to unseen identifiers or zone labels, "
  "<b>not to new locations</b>.")

H("4. Validation design (Steps 5 to 10)")
tab([["Partition / strategy", "Definition"],
     ["Development", "12,702 oldest rows"], ["Gap", "48 rows (24 h)"], ["Final test", "2,250 latest rows (15%), not used in Part 1"],
     ["Stratified (Step 6)", "10 folds x 3 repeats, split files saved"], ["Stratified (Step 11)", "5 folds, seed 42"],
     ["Temporal", "TimeSeriesSplit, 5 folds, gap 48"], ["Group by sensor / zone", "GroupKFold, 5 folds"]], "Splits.")
P("Imputation, clipping (1st-99th percentiles), scaling and encoding are fitted on each training fold inside a scikit-learn Pipeline. "
  "Engineered features are hour_sin, hour_cos and, per sensor, lag1, lag2 and the mean of the three previous readings of seven variables; past values only, never the target. "
  "In the leakage_controlled set, no feature is derived from the three excluded variables. Past sensor readings are assumed available at prediction time.")

H("5. Experiments (Step 11)")
P("Models: Logistic Regression, KNN (k=15), Random Forest and LightGBM (100 trees each); class_weight=balanced except for KNN. These four were chosen by us because no list was assigned in our material. "
  "No hyperparameter tuning. C1 = median imputation, one-hot encoding, no scaling. For Logistic Regression and KNN, C4 and C5 are applied on top of standard scaling and compared with C3_standard; "
  "for tree models they are compared with C1. The raw data has no missing values, so imputation (C2) only matters for the initial rows of the lag features: "
  "C2_C5_mean_impute is compared with C5 (median).")
p = a.pivot_table(index=["feature_set", "model_name", "preprocessing_config"], columns="validation_strategy", values="macro_f1_mean")[ORDER]
tab([["feature set", "model", "config"] + ORDER] + [list(i) + [f"{v:.3f}" for v in r] for i, r in zip(p.index, p.values)], "Mean macro-F1 over 5 folds.")
tab([["strategy", "features", "model / config", "acc.", "macro-F1 (std)", "weighted-F1", "bal. acc."]] +
    [[r.validation_strategy, r.feature_set, f"{r.model_name} {r.preprocessing_config}", f"{r.accuracy_mean:.3f}",
      f"{r.macro_f1_mean:.3f} ({r.macro_f1_std:.3f})", f"{r.weighted_f1_mean:.3f}", f"{r.balanced_accuracy_mean:.3f}"] for r in best.itertuples()],
    "Best configuration (by macro-F1) per strategy and feature set.")
CL = ["Adverse", "Dry_Stress", "Heat_Stress", "High_Humidity", "Optimal"]
tab([["strategy", "features"] + [f"{c} P/R/F1" for c in CL]] +
    [[r["validation_strategy"], r["feature_set"]] + ["/".join(f"{r[f'{m}_{c}_mean']:.2f}" for m in ("precision", "recall", "f1")) for c in CL]
     for _, r in best.iterrows()], "Per-class precision, recall and F1 of the best configurations.")
t = a.groupby("model_name")[["train_time_s_mean", "inference_time_s_mean"]].mean()
tab([["model", "train time (s/fold)", "inference time (s/fold)"]] + [[i, f"{r.iloc[0]:.2f}", f"{r.iloc[1]:.3f}"] for i, r in t.iterrows()],
    "Average times (they depend on the machine).")
fig("cv_results_comparison.png", "Macro-F1 by model, configuration and strategy.", 400)
fig("confusion_matrix.png", "Row-normalised confusion matrices, aggregated over folds, best configurations.", 280)

H("6. Discussion")
P("<b>Full set.</b> Random Forest and LightGBM reach about 0.99 macro-F1. This mostly reflects recovery of the threshold labelling rule and should not be read as agronomic predictive skill.")
P("<b>Leakage-controlled set.</b> The best macro-F1 falls to about 0.47-0.48. Dry_Stress is the hardest class (F1 about 0.17-0.19), consistent with the removal of soil moisture. "
  "Optimal remains the easiest (F1 about 0.70). This drop is part of the analysis, not a failure.")
P("<b>Preprocessing.</b> Scaling matters for Logistic Regression and KNN (full set: about 0.59 to 0.80 and 0.35 to 0.53). Clipping and imputation choice change little. "
  "Engineered features do not give a consistent gain and reduce KNN performance on the full set. Unscaled Logistic Regression (C1) did not fully converge.")
P("<b>Strategies.</b> Stratified and group results are very close, as expected since sensors and zones are not stable sites. Temporal scores are often slightly lower, "
  "with a larger fold-to-fold spread on the leakage-controlled set (first fold has only about 2,000 training rows). Temporal validation is the reference for predicting later observations.")
P("<b>Carried forward.</b> Full set: Random Forest and LightGBM with C1. Leakage-controlled set: LightGBM with C1.")
P("<b>Confusions.</b> Full set: errors are below 1% of a class, mostly between Adverse and Optimal or towards Adverse. "
  "Leakage-controlled set (last figure of Section 5, lower row): about 48 to 49% of Dry_Stress rows are predicted Optimal, about 29 to 36% of Heat_Stress rows are predicted Adverse, "
  "and about 24 to 27% of Adverse rows are predicted Optimal, for all four strategies.")
P("<b>Consistency across folds.</b> Full set: fold macro-F1 of the best configurations stays between 0.990 and 0.998. Leakage-controlled: 0.475-0.494 by sensor, "
  "0.452-0.501 by zone, 0.469-0.503 stratified and 0.438-0.509 temporal, so temporal results depend most on the period.")
H("7. Limitations")
P("Labels appear rule-generated; the rule is our reconstruction, not an official specification. No tuning, ablation, significance test or explainability (Part 2). "
  "Differences of a few thousandths between configurations are not tested and should not be interpreted. Descriptive plots of Phase 1 use all rows and were not used to fit transformations. "
  "The workflow mentions PM2.5; we interpret it as our target, environmental_condition.")
SimpleDocTemplate(str(ROOT / "Report" / "Group15_Report.pdf"), pagesize=A4, leftMargin=50, rightMargin=50).build(story)
