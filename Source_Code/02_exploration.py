"""
02_exploration.py  -  Phase 1: descriptive exploration of the cleaned dataset.

Reads  : Data/data_clean.csv, Data/data_metadata.csv
Writes : Data/Exploratory_Data.csv      (schema from All_files_CSV.pdf)
         Data/class_distribution.csv
         Data/feature_separability.csv  (Fisher discriminant ratio per variable)
         Data/class_silhouette.csv      (silhouette per class)
         Data/pca_explained_variance.csv
         Results/Figures/*.png          (histograms, boxplots, barplots, correlation heatmap, PCA, t-SNE)

These are global descriptive results. They are NOT used to fit any transformation or to select features.
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config import DATA, FIGURES, SEED

warnings.filterwarnings("ignore")
FIGURES.mkdir(parents=True, exist_ok=True)

TARGET = "environmental_condition"
CONTAMINATION = 0.01          # share of points flagged by Isolation Forest / LOF (exploratory only)
REVIEW_COLS = {"soil_moisture_pct", "relative_humidity_pct", "air_temperature_c"}

FAMILY = {
    "air_temperature_c": "Environmental", "solar_radiation_w_m2": "Environmental",
    "light_intensity_lux": "Environmental", "leaf_wetness_pct": "Environmental",
    "evapotranspiration_mm": "Environmental",
    "relative_humidity_pct": "Atmospheric", "atmospheric_pressure_hpa": "Atmospheric",
    "wind_speed_m_s": "Atmospheric", "wind_direction_deg": "Atmospheric",
    "rainfall_mm": "Atmospheric", "co2_ppm": "Atmospheric",
    "soil_temperature_c": "Soil", "soil_moisture_pct": "Soil", "soil_ph": "Soil", "soil_ec_ds_m": "Soil",
    "nitrogen_mg_kg": "Soil", "phosphorus_mg_kg": "Soil", "potassium_mg_kg": "Soil",
    "crop_type": "Crop", "growth_stage": "Crop",
    "battery_level_pct": "IoT", "signal_strength_dbm": "IoT", "sensor_status": "IoT",
    "timestamp": "Temporal", TARGET: "Target",
}

# ------------------------------------------------------------------ load
clean = pd.read_csv(DATA / "data_clean.csv")
meta = pd.read_csv(DATA / "data_metadata.csv")
n = len(clean)
y = clean[TARGET]

numeric = [c for c in clean.select_dtypes("number").columns if c != "row_id"]
categorical = [c for c in clean.columns if c in ("crop_type", "growth_stage", "sensor_status")]

# duplicates on key variables (timestamp, node, zone)
key = clean[["row_id", "timestamp"]].merge(meta[["row_id", "sensor_node_id", "field_zone"]], on="row_id")
n_dup_key = int(key[["timestamp", "sensor_node_id", "field_zone"]].duplicated().sum())

# ------------------------------------------------------------------ multivariate helpers
corr = clean[numeric].corr().abs()
corr = pd.DataFrame(np.where(np.eye(len(numeric), dtype=bool), 0.0, corr.values), index=numeric, columns=numeric)
Xv = clean[numeric].assign(const=1.0)
vif = {c: variance_inflation_factor(Xv.values, i) for i, c in enumerate(numeric)}

# ------------------------------------------------------------------ one row per variable
rows = []
for c in ["timestamp"] + numeric + categorical + [TARGET]:
    r = {"variable": c, "family": FAMILY.get(c, "Other"), "n_total": n,
         "n_missing": int(clean[c].isna().sum()), "pct_missing": round(float(clean[c].isna().mean() * 100), 3),
         "n_unique": int(clean[c].nunique()), "n_duplicates_key": n_dup_key}
    notes = []

    if c == "timestamp":
        r["type"] = "datetime"
        notes.append(f"range {clean[c].min()} to {clean[c].max()}; strictly 30-min steps")
    elif c in numeric:
        x = clean[c].dropna()
        r["type"] = "numeric"
        q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        r.update({"min": x.min(), "q1": q1, "median": med, "q3": q3, "max": x.max(), "mean": x.mean(),
                  "std": x.std(), "skewness": stats.skew(x), "kurtosis": stats.kurtosis(x), "iqr": iqr})
        n_iqr = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
        n_z = int((np.abs(stats.zscore(x)) > 3).sum())
        col = x.values.reshape(-1, 1)
        n_if = int((IsolationForest(contamination=CONTAMINATION, random_state=SEED).fit_predict(col) == -1).sum())
        n_lof = int((LocalOutlierFactor(n_neighbors=20, contamination=CONTAMINATION).fit_predict(col) == -1).sum())
        for tag, v in [("iqr", n_iqr), ("z", n_z), ("if", n_if), ("lof", n_lof)]:
            r[f"n_out_{tag}"] = v
            r[f"pct_out_{tag}"] = round(v / len(x) * 100, 3)
        r["max_abs_corr"] = round(float(corr[c].max()), 4)
        r["corr_partner"] = corr[c].idxmax()
        r["vif"] = round(float(vif[c]), 3)
        groups = [g[c].dropna().values for _, g in clean.groupby(TARGET)]
        F, p = stats.f_oneway(*groups)
        r["target_assoc"] = f"anova_F={F:.1f}"
        r["target_pval"] = p
        if r["max_abs_corr"] > 0.9:
            notes.append(f"collinear with {r['corr_partner']}")
        if r["vif"] > 10:
            notes.append("VIF > 10")
        if c in REVIEW_COLS:
            notes.append("TARGET RULE: target is defined by thresholds on this variable (see cleaning_decisions.csv)")
    elif c in categorical:
        r["type"] = "categorical"
        r["modalities"] = int(clean[c].nunique())
        chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(clean[c], y))
        r["target_assoc"] = f"chi2={chi2:.1f}"
        r["target_pval"] = p
    else:  # target
        r["type"] = "categorical"
        r["modalities"] = int(clean[c].nunique())
        counts = clean[c].value_counts()
        notes.append(f"imbalance ratio {counts.max() / counts.min():.1f}:1 (largest/smallest class)")

    r["notes"] = "; ".join(notes)
    rows.append(r)

cols = ["variable", "family", "type", "n_total", "n_missing", "pct_missing", "n_unique", "n_duplicates_key",
        "min", "q1", "median", "q3", "max", "mean", "std", "skewness", "kurtosis", "iqr",
        "n_out_iqr", "pct_out_iqr", "n_out_z", "pct_out_z", "n_out_if", "pct_out_if", "n_out_lof", "pct_out_lof",
        "max_abs_corr", "corr_partner", "vif", "modalities", "target_assoc", "target_pval", "notes"]
eda = pd.DataFrame(rows).reindex(columns=cols)
(DATA / "Exploratory_data.csv").unlink(missing_ok=True)  # old spelling (Windows ignores case)
eda.to_csv(DATA / "Exploratory_Data.csv", index=False)

# ------------------------------------------------------------------ class distribution
counts = y.value_counts()
class_dist = pd.DataFrame({"class": counts.index, "count": counts.values,
                           "percentage": (counts.values / n * 100).round(2)})
class_dist.to_csv(DATA / "class_distribution.csv", index=False)

# ------------------------------------------------------------------ figures
sns.set_theme(style="whitegrid")
order = list(counts.index)


def grid(plot_fn, fname, title):
    ncols = 4
    nrows = int(np.ceil(len(numeric) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    for ax, c in zip(axes.ravel(), numeric):
        plot_fn(ax, c)
    for ax in axes.ravel()[len(numeric):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


grid(lambda ax, c: (sns.histplot(clean[c], bins=40, ax=ax), ax.set_xlabel(c), ax.set_ylabel("")),
     "hist_numeric.png", "Histograms of numeric variables")
grid(lambda ax, c: (sns.boxplot(x=clean[c], ax=ax, fliersize=2), ax.set_xlabel(c)),
     "boxplots_numeric.png", "Boxplots of numeric variables")

fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(x=counts.index, y=counts.values, order=order, ax=ax)
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v}\n({v / n * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
ax.set_title("Class distribution (environmental_condition)")
ax.set_xlabel("")
ax.set_ylabel("rows")
fig.savefig(FIGURES / "class_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, len(categorical), figsize=(5 * len(categorical), 4))
for ax, c in zip(np.atleast_1d(axes), categorical):
    sns.countplot(x=clean[c], ax=ax)
    ax.set_title(c)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig(FIGURES / "categorical_barplots.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(clean[numeric].corr(method="pearson"), cmap="coolwarm", center=0, ax=ax,
            annot=True, fmt=".1f", annot_kws={"size": 6}, cbar_kws={"shrink": 0.7})
ax.set_title("Pearson correlation matrix")
fig.savefig(FIGURES / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Spearman (rank) correlation, next to Pearson
spearman = clean[numeric].corr(method="spearman")
spearman.to_csv(DATA / "correlations_spearman.csv")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(spearman, cmap="coolwarm", center=0, ax=ax, annot=True, fmt=".1f",
            annot_kws={"size": 6}, cbar_kws={"shrink": 0.7})
ax.set_title("Spearman correlation matrix")
fig.savefig(FIGURES / "correlation_heatmap_spearman.png", dpi=150, bbox_inches="tight")
plt.close(fig)
high = [(a, b, round(float(spearman.loc[a, b]), 3)) for i, a in enumerate(numeric)
        for b in numeric[i + 1:] if abs(spearman.loc[a, b]) > 0.9]
print(f"Spearman pairs with |rho| > 0.9: {high or 'none'}")

# ------------------------------------------------------------------ class separability and projections
# Exploratory only: scaling here is for visualisation and is not reused for modelling.
Xs = pd.DataFrame(StandardScaler().fit_transform(clean[numeric]), columns=numeric)


def strat_sample(n_max):
    """Stratified random subsample (same class proportions), reproducible."""
    frac = min(1.0, n_max / n)
    return clean.groupby(TARGET, group_keys=False).sample(frac=frac, random_state=SEED).index


# (a) Fisher discriminant ratio per variable = between-class variance / within-class variance
g = clean.groupby(TARGET)[numeric]
class_n = g.size()
between = ((g.mean() - clean[numeric].mean()) ** 2).mul(class_n, axis=0).sum()
within = g.var(ddof=0).mul(class_n, axis=0).sum()
fisher = (between / within).sort_values(ascending=False)
pd.DataFrame({"variable": fisher.index, "fisher_ratio": fisher.values}).to_csv(
    DATA / "feature_separability.csv", index=False)

# (b) Silhouette per class, on all numeric variables and on the three variables that define the target
idx_sil = strat_sample(5000)
y_sil = y.loc[idx_sil].reset_index(drop=True)
sil_rows = []
for name, cols_ in {"all_numeric": numeric, "three_rule_variables": sorted(REVIEW_COLS)}.items():
    Z = StandardScaler().fit_transform(clean.loc[idx_sil, cols_])
    sil = silhouette_samples(Z, y_sil)
    base = {"feature_set": name, "n_features": len(cols_), "n_samples": len(idx_sil)}
    sil_rows.append({**base, "class": "ALL", "silhouette": sil.mean()})
    for k in order:
        sil_rows.append({**base, "class": k, "silhouette": sil[(y_sil == k).values].mean()})
sil_df = pd.DataFrame(sil_rows)
sil_df.to_csv(DATA / "class_silhouette.csv", index=False)

# (c) PCA on all numeric variables (fitted on the whole dataset, exploration only)
pca = PCA(random_state=SEED).fit(Xs)
evr = pca.explained_variance_ratio_
pd.DataFrame({"component": np.arange(1, len(evr) + 1), "explained_variance_ratio": evr,
              "cumulative": evr.cumsum()}).to_csv(DATA / "pca_explained_variance.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(np.arange(1, len(evr) + 1), evr, label="per component")
ax.plot(np.arange(1, len(evr) + 1), evr.cumsum(), color="C1", marker="o", label="cumulative")
ax.set_xlabel("principal component")
ax.set_ylabel("explained variance ratio")
ax.set_title("PCA - explained variance")
ax.legend()
fig.savefig(FIGURES / "pca_variance.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 2-D projections on a stratified subsample (readable plots, reasonable runtime)
idx_proj = strat_sample(3000)
y_proj = y.loc[idx_proj]


def scatter_plot(coords, fname, title, xlab, ylab):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=y_proj.values, hue_order=order, s=10, alpha=0.7, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.legend(title="class", markerscale=2)
    fig.savefig(FIGURES / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


pcs = pca.transform(Xs.loc[idx_proj])[:, :2]
scatter_plot(pcs, "pca_scatter.png", f"PCA (PC1 + PC2 = {evr[:2].sum() * 100:.1f}% of variance)",
             f"PC1 ({evr[0] * 100:.1f}%)", f"PC2 ({evr[1] * 100:.1f}%)")

tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(Xs.loc[idx_proj])
scatter_plot(tsne, "tsne_scatter.png", f"t-SNE ({len(idx_proj)} sampled rows)", "t-SNE 1", "t-SNE 2")
# ------------------------------------------------------------------ summary
print(f"Exploratory_Data.csv : {eda.shape[0]} variables x {eda.shape[1]} columns")
print("\nClass distribution:")
print(class_dist.to_string(index=False))
print(f"\nHighly correlated pairs (|r| > 0.9): "
      f"{[(c, corr[c].idxmax()) for c in numeric if corr[c].max() > 0.9] or 'none'}")
print(f"Max VIF: {max(vif.values()):.2f} ({max(vif, key=vif.get)})")
print(f"Duplicates on key (timestamp, node, zone): {n_dup_key}")
print(f"\nTop Fisher ratios: {fisher.head(5).round(3).to_dict()}")
print("Silhouette (higher = better separated classes):")
print(sil_df.pivot(index="class", columns="feature_set", values="silhouette").round(3).to_string())
print(f"PCA: PC1+PC2 explain {evr[:2].sum() * 100:.1f}% of variance; {int((evr.cumsum() < 0.9).sum()) + 1} components for 90%")
print(f"Figures saved in {FIGURES}")