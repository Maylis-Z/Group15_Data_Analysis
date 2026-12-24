"""Builds Report/Group15_Report.pdf from the generated CSV files and figures.
Every number in the report is read from the outputs of scripts 01-07."""
import json

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from config import ROOT, DATA, TABLES, FIGURES

MEMBERS = "Zerguini Maylis, Belouahar Sofia"         
INSTRUCTOR = "Belattar Khadidja"
DATE = "24 December 2026"
LOGO = ROOT / "Report" / "ensta_logo.png"
NAVY, RED = colors.HexColor("#28432B"), colors.HexColor("#48793E")
WIDTH = A4[0] - 100

S = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=S["BodyText"], fontSize=10, leading=14, spaceAfter=6, alignment=4)
H1 = ParagraphStyle("h1", parent=S["Heading1"], fontSize=15, textColor=NAVY, spaceBefore=12, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=S["Heading2"], fontSize=12, textColor=RED, spaceBefore=8, spaceAfter=5)
CAP = ParagraphStyle("cap", parent=S["BodyText"], fontSize=8.5, leading=11, alignment=1, textColor=colors.HexColor("#444444"))
CELL = ParagraphStyle("cell", parent=S["BodyText"], fontSize=7.5, leading=9)
HEAD = ParagraphStyle("head", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
CENTER = ParagraphStyle("center", parent=BODY, alignment=1, fontSize=12, leading=18)

story, nf, nt = [], [0], [0]


class Doc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            self.notify("TOCEntry", (0 if f.style.name == "h1" else 1, f.getPlainText(), self.page))


def h1(t):
    story.extend([CondPageBreak(150), Paragraph(t, H1)])


def h2(t):
    story.extend([CondPageBreak(100), Paragraph(t, H2)])


def p(t):
    story.append(Paragraph(t, BODY))


def bullets(items):
    for t in items:
        story.append(Paragraph(t, BODY, bulletText="•"))


later = []          # large figures moved to the appendix to keep the main text short


def defer(name, caption, maxh):
    later.append((name, caption, maxh))


def fig(name, caption, maxh=300):
    path = FIGURES / name
    w, h = PILImage.open(path).size
    s = min(WIDTH / w, maxh / h)
    nf[0] += 1
    story.append(KeepTogether([Image(str(path), w * s, h * s),
                               Paragraph(f"Figure {nf[0]}. {caption}", CAP), Spacer(1, 8)]))


def tab(header, rows, caption, widths=None):
    nt[0] += 1
    data = [[Paragraph(str(x), HEAD) for x in header]] + [[Paragraph(str(x), CELL) for x in r] for r in rows]
    t = Table(data, colWidths=widths or [WIDTH / len(header)] * len(header), repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#bbbbbb")),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f7")]),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.extend([CondPageBreak(90), Paragraph(f"Table {nt[0]}. {caption}", CAP), Spacer(1, 3), t, Spacer(1, 10)])


def read(name, folder=DATA):
    return pd.read_csv(folder / name)


def js(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def pct(x):
    return f"{100 * x:.1f}%"


def span(s):
    return f"{s.min():.3f}" if f"{s.min():.3f}" == f"{s.max():.3f}" else f"{s.min():.3f} to {s.max():.3f}"


# ------------------------------------------------------------------ data
ORDER = ["stratified", "temporal", "group_sensor", "group_zone"]
NAMES = {"stratified": "Stratified", "temporal": "Temporal", "group_sensor": "Group by sensor", "group_zone": "Group by zone"}
FS = {"full": "Full", "leakage_controlled": "Leakage-controlled"}
man = js("dataset_manifest.json")
eda = read("Exploratory_Data.csv")
num = eda[eda.type == "numeric"]
cls = read("class_distribution.csv")
split = js("split_summary.json")["partitions"]
temporal = read("Exploratory_temporal.csv")
spatial = read("spatial_diagnostics.csv")
sensors = spatial[spatial.candidate == "sensor_node_id"]
audit = read("dataset_audit.csv")
res = read("compare_cv_results.csv", TABLES)
best = read("best_configurations.csv", TABLES).set_index(["feature_set", "validation_strategy"])
folds = read("fold_metrics.csv", TABLES)
effects = read("preprocessing_effects.csv", TABLES)
preds = pd.read_csv(TABLES / "fold_predictions.csv",
                    usecols=["validation_strategy", "feature_set", "model_name", "preprocessing_config", "y_true", "y_pred"])
CLASSES = sorted(cls["class"])
n_rows, n_pred = man["n_rows_raw"], len(man["predictor_columns"])
n_restricted = len(man["feature_sets"]["leakage_controlled"])
t_info = temporal[temporal.variable == "timestamp"].set_index("measure").value
full_best, lc_best = best.loc["full"], best.loc["leakage_controlled"]

# ------------------------------------------------------------------ cover page
w, h = PILImage.open(LOGO).size
story.extend([Spacer(1, 20), Image(str(LOGO), 120, 120 * h / w), Spacer(1, 30),
              Paragraph("École Nationale Supérieure des Technologies Avancées", CENTER),
                            Paragraph("2nd-year Engineering Cycle - Artificial Intelligence and Applications<br/>Academic year 2026-2027", CENTER), Spacer(1, 45),
              Paragraph("Precision Agriculture Monitoring<br/>Using Machine Learning Models",
                        ParagraphStyle("title", parent=S["Title"], fontSize=23, leading=29, textColor=NAVY)),
              Spacer(1, 10),
              Paragraph("Mini-project, Part 1: Data Exploration, Cleaning and Cross-Validation",
                        ParagraphStyle("sub", parent=CENTER, textColor=RED, fontSize=13)), Spacer(1, 70),
              Paragraph("<b>Group 15</b>" + (f"<br/>{MEMBERS}" if MEMBERS else ""), CENTER),
              Paragraph(f"Instructor: {INSTRUCTOR}", CENTER), Paragraph(DATE, CENTER), PageBreak()])

# ------------------------------------------------------------------ abstract + contents
story.append(Paragraph("Abstract", ParagraphStyle("abs", parent=H1)))
p(f"We prepare and study a precision agriculture dataset of {n_rows:,} sensor readings with a five-class target, "
  "environmental_condition. We remove variables that reveal the target, examine the temporal and spatial structure, "
  "build the validation splits, and compare Decision Tree and Random Forest under four validation strategies and five "
  f"preprocessing configurations. With all {n_pred} predictors, the best macro-F1 is {span(full_best.macro_f1_mean)}. "
  "Without the three variables that almost define the target, it is "
  f"<b>{span(lc_best.macro_f1_mean)}</b>. The high scores mainly show that the models recover a labelling rule.")
toc = TableOfContents()
toc.levelStyles = [ParagraphStyle("toc1", parent=BODY, fontName="Helvetica-Bold", spaceAfter=1),
                   ParagraphStyle("toc2", parent=BODY, leftIndent=18, fontSize=9, spaceAfter=0)]
story.extend([Spacer(1, 8), Paragraph("Contents", ParagraphStyle("ct", parent=H1)), toc, PageBreak()])

# ------------------------------------------------------------------ 1
h1("1. Introduction")
p("IoT sensors in precision agriculture measure soil and weather conditions. The task here is to classify the "
  "environmental condition of each reading. Part 1 answers four practical questions:")
bullets(["Is the data clean, and does any input reveal the target?",
         "Is there a temporal or spatial structure that validation must respect?",
         "How can training and validation data be separated without leakage?",
         "How do Decision Tree and Random Forest behave under different validation strategies and preprocessing choices?"])

# ------------------------------------------------------------------ 2
h1("2. Dataset and cleaning")
h2("2.1 Source and audit")
p(f"Source: <i>Precision Agriculture Monitoring Dataset</i>, Kaggle (<a href='{audit.source.iloc[0]}' color='blue'>dataset page</a>). "
  f"License: {audit.license.iloc[0]}. It has {n_rows:,} rows and {man['n_columns_raw']} columns, from "
  f"{t_info['min']} to {t_info['max']}. The distribution figures are in Appendix B. Units are inferred from the column names (Data/dataset_audit.csv).")
quality = read("data_quality_report.csv")
n_missing = int(pd.to_numeric(quality[quality.check == "n_missing"].result).sum())
n_invalid = int(pd.to_numeric(quality[quality.level == "invalid_values"].result).sum())
n_dup = int(pd.to_numeric(quality[quality.check == "n_fully_duplicated_rows"].result).iloc[0])
tab(["Check", "Result"], [["Missing cells", n_missing], ["Fully duplicated rows", n_dup],
                          ["Duplicated timestamps", t_info["duplicates"]], ["Physically invalid values", n_invalid],
                          ["Irregular time intervals", t_info["irregular_intervals"]], ["Rows removed", n_rows - man["n_rows_clean"]]],
    "Quality checks.", [WIDTH * .6, WIDTH * .4])
h2("2.2 Target leakage")
p("A permanent row_id identifies every raw row. Three columns are removed because they reveal the target: irrigation_status "
  "is On exactly when the class is Dry_Stress, and irrigation amount and water flow are zero when it is Off. Sensor, zone "
  "and coordinates are kept as metadata, not as predictors. No value is modified at this stage.")
p("A second risk remains. A threshold rule on soil moisture, relative humidity and air temperature, which we reconstructed "
  f"from the data, reproduces the target for {man['target_rule_accuracy']:.2%} of rows. The assignment asks to remove "
  "variables from which the target is derived. We therefore run every experiment on two feature sets, so that the effect "
  "of these variables is visible:")
tab(["Feature set", "Predictors", "Content"],
    [["Full", n_pred, "All predictors left after removing the irrigation columns (comparison only)"],
     ["Leakage-controlled", n_restricted, "Also without soil moisture, humidity, air temperature and their lag features"]],
    "The two feature sets.", [WIDTH * .22, WIDTH * .13, WIDTH * .65])

# ------------------------------------------------------------------ 3
h1("3. Exploratory analysis")
h2("3.1 Target distribution")
tab(["Class", "Rows", "Share"], [[r["class"], f"{r['count']:,}", f"{r.percentage:.2f}%"] for _, r in cls.iterrows()],
    "Class distribution.")
p(f"The imbalance ratio is {cls['count'].max() / cls['count'].min():.1f}:1, above the 3:1 threshold of the assignment. "
  "Macro-F1 and balanced accuracy are therefore the main metrics, and class weighting is tested.")
fig("class_distribution.png", "Class distribution.", 190)
h2("3.2 Descriptive statistics and outliers")
tab(["Variable", "Min", "Median", "Mean", "Max", "Std", "Skew", "Kurtosis", "IQR out.", "z out."],
    [[r.variable] + [f"{v:.4g}" for v in (r["min"], r["median"], r["mean"], r["max"], r["std"])] +
     [f"{r["skewness"]:.2f}", f"{r["kurtosis"]:.2f}", int(r.n_out_iqr), int(r.n_out_z)] for _, r in num.iterrows()],
    "Univariate statistics of the numeric variables.", [WIDTH * .235] + [WIDTH * .085] * 9)
top = num.nlargest(3, "pct_out_iqr")
p("Outliers were measured with IQR, z-score, Isolation Forest and LOF, one variable at a time. Isolation Forest and LOF "
  "use a fixed contamination of 1%, so their counts are not evidence of real anomalies. The highest IQR outlier shares are: "
  + ", ".join(f"{r.variable} ({r.pct_out_iqr:.1f}%)" for r in top.itertuples()) +
  ". Extreme values may be real events, so none is removed; clipping is tested inside the training folds.")
defer("hist_numeric.png", "Histograms of numeric variables.", 330)
defer("boxplots_numeric.png", "Boxplots of numeric variables.", 330)
defer("categorical_barplots.png", "Categorical variables.", 170)
h2("3.3 Correlations")
rho = read("correlations_spearman.csv").set_index("Unnamed: 0")
pairs = [(a, b, rho.loc[a, b]) for i, a in enumerate(rho.columns) for b in rho.columns[i + 1:]]
a_, b_, v_ = max(pairs, key=lambda x: abs(x[2]))
p(f"The largest Spearman correlation is between {a_} and {b_} ({v_:.2f}). {sum(abs(v) > .9 for *_, v in pairs)} pair(s) exceed "
  f"0.9 in absolute value. The largest variance inflation factor is {num.vif.max():.1f} ({num.loc[num.vif.idxmax(), 'variable']}).")
fig("correlation_heatmap.png", "Pearson correlation matrix.", 340)
defer("correlation_heatmap_spearman.png", "Spearman correlation matrix.", 340)
h2("3.4 Class separability")
fisher = read("feature_separability.csv").head(5)
sil = read("class_silhouette.csv")
pca = read("pca_explained_variance.csv")
tab(["Variable", "Fisher ratio"], [[r.variable, f"{r.fisher_ratio:.3f}"] for r in fisher.itertuples()],
    "Five most discriminant numeric variables.", [WIDTH * .6, WIDTH * .4])
sp = sil.pivot(index="class", columns="feature_set", values="silhouette")
tab(["Class"] + list(sp.columns), [[i] + [f"{v:.3f}" for v in r] for i, r in zip(sp.index, sp.values)],
    "Silhouette per class (higher means better separated).")
p(f"The first two principal components explain only {pct(pca.cumulative.iloc[1])} of the variance, and "
  f"{int((pca.cumulative < .9).sum()) + 1} components are needed for 90%. Two-dimensional projections therefore give only "
  "a partial view of class overlap. These global descriptions are not used to fit transformations or select features.")
defer("pca_variance.png", "PCA explained variance.", 180)
defer("pca_scatter.png", "PCA projection.", 280)
fig("tsne_scatter.png", "t-SNE projection.", 280)

# ------------------------------------------------------------------ 4
h1("4. Temporal analysis")
h2("4.1 Time axis and dependence")
p(f"The timestamps are chronological, with a median interval of {float(t_info['median_interval_min']):.0f} minutes, "
  f"{t_info['irregular_intervals']} irregular intervals and {t_info['duplicates']} duplicates. Dependence tests use only the "
  "rows before the final test period.")


def tv(variable, measure):
    s = temporal[(temporal.variable == variable) & (temporal.measure == measure)].value
    return float(s.iloc[0]) if len(s) else float("nan")


tvars = list(temporal[temporal.measure == "ADF_pvalue"].variable)
tab(["Variable", "ACF lag 1", "ACF 24 h", "ADF p", "KPSS p", "Ljung-Box p (48)", "Share explained by hour"],
    [[v] + [f"{tv(v, m):.3f}" for m in ("ACF_lag1", "ACF_lag48_24h", "ADF_pvalue", "KPSS_pvalue", "LjungBox_pvalue_lag48")] +
     [pct(tv(v, "variance_share_explained_by_hour"))] for v in tvars], "Temporal diagnostics.",
    [WIDTH * .25] + [WIDTH * .125] * 6)
p("A small ADF p-value rejects a unit root; a KPSS p-value above 0.05 does not reject level stationarity; a small "
  "Ljung-Box p-value indicates autocorrelation. None of these tests proves that the future will behave like the past.")
drift = temporal[temporal.measure.astype(str).str.startswith("monthly_share")]
dv = drift.assign(value=drift.value.astype(float)).pivot(index="variable", columns="measure", values="value")
tab(["Class", "Lowest monthly share", "Highest monthly share"],
    [[i, pct(r.monthly_share_min), pct(r.monthly_share_max)] for i, r in dv.iterrows()], "Target drift across months.")
defer("timestamp_checks.png", "Intervals and daily observation counts.", 240)
defer("variables_over_time.png", "Daily mean and range of the main variables.", 420)
defer("acf_pacf.png", "ACF and PACF.", 520)
defer("seasonality_mesure.png", "Hourly profiles.", 320)
defer("date_per_hour.png", "Observations and class share per hour.", 270)
fig("target_drift_mesure.png", "Class share per month (the last month is partial).", 220)
h2("4.2 Lead-lag relationships")
ll = read("lead_lag_analysis.csv")
sel = ll[ll.selected]
tab(["x", "y", "Best lag (steps)", "Correlation", "Direction"],
    [[r.x, r.y, r.lag_steps, f"{r.correlation:.3f}", r.direction] for r in sel.itertuples()],
    "Strongest lag between sensor variables, within 6 hours.", [WIDTH * .27, WIDTH * .27, WIDTH * .13, WIDTH * .13, WIDTH * .2])
tl = read("lead_lag_target.csv")
tsel = tl[tl.selected]
tsel = tsel.loc[tsel.groupby("y").correlation.apply(lambda s: s.abs().idxmax())]
tab(["Target class", "Most related variable", "Lag (steps)", "Correlation"],
    [[r.y.replace("target=", ""), r.x, r.lag_steps, f"{r.correlation:.3f}"] for r in tsel.itertuples()],
    "Strongest lead-lag relation with each target class (0/1 indicator).")
p("A negative lag uses a future value of x and is never used as a feature. The lags are computed on the global sequence, "
  "which alternates between sensors, so they do not describe one sensor's own history.")
defer("lead_lag_plot.png", "Cross-correlations between sensor variables.", 420)
defer("lead_lag_target_plot.png", "Cross-correlations with each target class.", 460)
h2("4.3 Decision")
p("Temporal validation is <b>feasible</b> because the time axis is ordered and regular, and it is <b>needed</b> if the model "
  "is used to classify later observations. We use TimeSeriesSplit with 5 folds and a 48-row (24 h) gap, and keep "
  "stratified validation only as a random-split reference.")

# ------------------------------------------------------------------ 5
h1("5. Sensors and spatial groups")
p(f"There are {len(sensors)} sensors, with {sensors.n_observations.min()} to {sensors.n_observations.max()} readings each. "
  f"Each sensor appears in {sensors.n_field_zone.min()} to {sensors.n_field_zone.max()} field zones, and its latitude spread is on "
  f"average {sensors.lat_std_ratio_to_global.mean():.2f} times that of the whole dataset. No stable physical site can be "
  "identified. Group validation by sensor and by zone is run because the workflow requires it, but it only measures "
  "generalisation to unseen identifiers or zone labels, <b>not to new locations</b>.")

# ------------------------------------------------------------------ 6
h1("6. Validation design and preprocessing")
tab(["Partition", "Rows", "Start", "End"],
    [[k.capitalize(), f"{v['n']:,}", v["start"], v["end"]] for k, v in split.items()], "Chronological partitions.")
p("The final test set is locked and not used in Part 1. All folds are created inside the development set.")
tab(["Strategy", "Definition", "What it measures"],
    [["Stratified (saved splits)", "10 folds x 3 repetitions", "Splits prepared for the next part"],
     ["Stratified (Step 11)", "5 folds, seed 42", "Random validation with class proportions kept"],
     ["Temporal", "TimeSeriesSplit, 5 folds, gap 48", "Prediction of later observations"],
     ["Group by sensor", "GroupKFold, 5 folds", "Unseen sensor identifiers"],
     ["Group by zone", "GroupKFold, 5 folds", "Unseen zone labels"]], "Validation strategies.",
    [WIDTH * .27, WIDTH * .33, WIDTH * .4])
tf = read("temporal_fold_summary.csv")
tab(["Fold", "Split", "Rows", "Start", "End"], [[r.fold_id, r.split, f"{r.n:,}", r.start, r.end] for r in tf.itertuples()],
    "Temporal folds.", [WIDTH * .08, WIDTH * .17, WIDTH * .11, WIDTH * .32, WIDTH * .32])
checks = read("leakage_checks.csv")
p(f"{int(checks.passed.sum())} of {len(checks)} automatic split checks pass (Data/leakage_checks.csv). Imputation, clipping "
  "and one-hot encoding are fitted on each training fold inside a scikit-learn Pipeline. Scaling is not tested because tree "
  "models do not need it. Engineered features are hour_sin, hour_cos and, per sensor, lag1, lag2 and the mean of the three "
  "previous readings of seven variables, using past values only. Since a sensor reports only every few hours, lag1 is not "
  "a 30-minute lag.")
tab(["Configuration", "Content", "Compared with"],
    [["C1_basic", "Median imputation, one-hot encoding", "Reference"],
     ["C1_balanced_weights", "C1 with class_weight=balanced", "C1_basic"],
     ["C4_clip", "C1 with clipping at the 1st and 99th percentiles", "C1_basic"],
     ["C5_features", "C1 with engineered temporal features", "C1_basic"],
     ["C2_C5_mean_impute", "C5 with mean instead of median imputation", "C5_features"]], "Preprocessing configurations.",
    [WIDTH * .25, WIDTH * .53, WIDTH * .22])
p("Models: DecisionTreeClassifier (default depth) and RandomForestClassifier (100 trees), seed 42, without "
  "hyperparameter tuning.")

# ------------------------------------------------------------------ 7
h1("7. Results")
h2("7.1 All configurations")
piv = res.pivot_table(index=["feature_set", "model_name", "preprocessing_config"], columns="validation_strategy",
                      values="macro_f1_mean")[ORDER]
tab(["Features", "Model", "Configuration"] + [NAMES[s] for s in ORDER],
    [[FS[i[0]], i[1], i[2]] + [f"{v:.3f}" for v in r] for i, r in zip(piv.index, piv.values)],
    "Mean macro-F1 over 5 folds.", [WIDTH * .17, WIDTH * .16, WIDTH * .23] + [WIDTH * .11] * 4)
fig("cv_results_comparison.png", "Macro-F1 by model, configuration and strategy.", 400)
h2("7.2 Best configurations")
rows = [(f, s, best.loc[(f, s)]) for f in FS for s in ORDER]
tab(["Features", "Strategy", "Model / configuration", "Accuracy", "Macro-F1 (std)", "Weighted-F1", "Balanced acc."],
    [[FS[f], NAMES[s], f"{r.model_name}<br/>{r.preprocessing_config}", f"{r.accuracy_mean:.3f}",
      f"{r.macro_f1_mean:.3f} ({r.macro_f1_std:.3f})", f"{r.weighted_f1_mean:.3f}", f"{r.balanced_accuracy_mean:.3f}"]
     for f, s, r in rows], "Best configuration by macro-F1.",
    [WIDTH * .15, WIDTH * .13, WIDTH * .23, WIDTH * .11, WIDTH * .16, WIDTH * .11, WIDTH * .11])
for f in FS:
    tab(["Class"] + [NAMES[s] for s in ORDER],
        [[c] + [" / ".join(f"{best.loc[(f, s)][f'{m}_{c}_mean']:.2f}" for m in ("precision", "recall", "f1")) for s in ORDER]
         for c in CLASSES], f"Per-class precision / recall / F1, {FS[f].lower()} set.")
h2("7.3 Stability across folds")
keys = ["validation_strategy", "feature_set", "model_name", "preprocessing_config"]
fr = []
for f, s, r in rows:
    x = folds[(folds[keys] == [s, f, r.model_name, r.preprocessing_config]).all(axis=1)].macro_f1
    fr.append([FS[f], NAMES[s], f"{x.min():.3f}", f"{x.max():.3f}", f"{x.max() - x.min():.3f}"])
tab(["Features", "Strategy", "Lowest fold", "Highest fold", "Range"], fr, "Fold-to-fold macro-F1 of the best configurations.")
h2("7.4 Effect of preprocessing")
eff = effects.groupby(["feature_set", "model_name", "configuration", "reference"]).delta_macro_f1_mean.mean().reset_index()
tab(["Features", "Model", "Configuration", "Reference", "Change in macro-F1"],
    [[FS[r.feature_set], r.model_name, r.configuration, r.reference, f"{r.delta_macro_f1_mean:+.3f}"] for r in eff.itertuples()],
    "Change against the reference, averaged over the four strategies (same folds).",
    [WIDTH * .2, WIDTH * .17, WIDTH * .26, WIDTH * .2, WIDTH * .17])
g, l = eff.loc[eff.delta_macro_f1_mean.idxmax()], eff.loc[eff.delta_macro_f1_mean.idxmin()]
p(f"The largest average gain is {g.delta_macro_f1_mean:+.3f} ({g.configuration}, {g.model_name}, {FS[g.feature_set].lower()} set) "
  f"and the largest loss is {l.delta_macro_f1_mean:+.3f} ({l.configuration}, {l.model_name}, {FS[l.feature_set].lower()} set). "
  "No significance test has been applied yet.")
times = res.groupby("model_name")[["train_time_s_mean", "inference_time_s_mean"]].mean()
tab(["Model", "Training time (s per fold)", "Inference time (s per fold)"],
    [[i, f"{r.train_time_s_mean:.3f}", f"{r.inference_time_s_mean:.3f}"] for i, r in times.iterrows()],
    "Average computation time (depends on the machine).")
h2("7.5 Confusions")
for f in FS:
    r = best.loc[(f, "temporal")]
    x = preds[(preds[keys] == ["temporal", f, r.model_name, r.preprocessing_config]).all(axis=1)]
    cm = pd.crosstab(x.y_true, x.y_pred, normalize="index")
    off = sorted(((cm.loc[a, b], a, b) for a in cm.index for b in cm.columns if a != b), reverse=True)[:3]
    p(f"<b>{FS[f]} set, temporal validation.</b> Most frequent confusions: " +
      "; ".join(f"{pct(v)} of {a} predicted as {b}" for v, a, b in off) + ".")
fig("confusion_matrix.png", "Row-normalised confusion matrices of the best configurations.", 300)

# ------------------------------------------------------------------ 8-10
h1("8. Discussion")
m = {f: best.loc[f].macro_f1_mean for f in FS}
f1 = pd.Series({c: lc_best[f"f1_{c}_mean"].mean() for c in CLASSES})
drop = (m["full"] - m["leakage_controlled"]).mean()
p(f"<b>Effect of the threshold variables.</b> Removing them lowers the best macro-F1 by {drop:.3f} on average. The full-set "
  "scores mostly reflect the recovery of the labelling rule, not agronomic predictive skill. The leakage-controlled scores "
  "are the more honest estimate.")
p(f"<b>Classes.</b> Without the threshold variables, {f1.idxmin()} is the hardest class (mean F1 {f1.min():.3f}) and "
  f"{f1.idxmax()} the easiest ({f1.max():.3f}).")
lm = m["leakage_controlled"]
p(f"<b>Validation strategies.</b> On the leakage-controlled set, the best macro-F1 is {lm.max():.3f} with "
  f"{NAMES[lm.idxmax()].lower()} validation and {lm.min():.3f} with {NAMES[lm.idxmin()].lower()} validation. Temporal "
  f"validation gives {lm['temporal']:.3f} and is the reference for predicting later data. Group results must not be read "
  "as proof of spatial robustness.")
p("<b>Configurations kept for the next part:</b> " + "; ".join(
    f"{FS[f].lower()} set, {best.loc[(f, 'temporal')].model_name} with {best.loc[(f, 'temporal')].preprocessing_config}"
    for f in FS) + " (selected on temporal validation).")
h1("9. Limitations")
bullets(["The labels appear to be generated by rules; our rule is a reconstruction, not an official specification.",
         "Other variables may still carry indirect information about the removed ones.",
         "Sensor identifiers and zones are not stable physical sites, so spatial generalisation cannot be tested.",
         "The best configuration is chosen on the same cross-validation scores that are reported, which is slightly optimistic.",
         "Outlier detection is univariate, and the assignment's other models belong to the wider comparative study.",
         "No hyperparameter tuning, final test evaluation, ablation, significance test or explainability yet (next part).",
         "The workflow text mentions PM2.5; we interpret it as our target, environmental_condition."])
h1("10. Conclusion")
p("Part 1 delivers a documented clean dataset, a leakage review, temporal and spatial diagnostics, saved validation splits "
  "and a comparison of two tree models. The main finding is the large gap between the two feature sets: "
  f"{span(m['full'])} with all predictors against {span(m['leakage_controlled'])} without the three threshold variables. "
  "The final test set remains untouched.")

# ------------------------------------------------------------------ appendix
story.append(PageBreak())
h1("Appendix A. Confusion matrices with the same configuration (C1_basic)")
for s in ORDER:
    fig(f"confusion_matrix_same_config_{s}.png", f"Decision Tree and Random Forest, {NAMES[s].lower()} validation.", 310)
h1("Appendix B. Additional figures (Sections 3 and 4)")
for item in later:
    fig(*item)
h1("Appendix C. Versions and reproduction")
p(f"Python {man['python']}, pandas {man['pandas']}, NumPy {man['numpy']}, scikit-learn {man['scikit_learn']}; random seed "
  f"{man['random_seed']}. All library versions are listed in requirements.txt. Run order: 01, 02, 03, 04, temporal_features, "
  "05, 06 (until complete), 07, 08.")


def footer(c, d):
    if d.page > 1:
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.grey)
        c.drawString(50, 28, "ENSTA - Group 15 - Precision Agriculture, Part 1")
        c.drawRightString(A4[0] - 50, 28, str(d.page))


Doc(str(ROOT / "Report" / "Group15_Report.pdf"), pagesize=A4, leftMargin=50, rightMargin=50,
    topMargin=50, bottomMargin=50, title="Group 15 - Part 1 Report").multiBuild(story, onFirstPage=footer, onLaterPages=footer)
print("Report/Group15_Report.pdf written")