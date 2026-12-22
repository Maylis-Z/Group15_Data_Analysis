"""Step 11.3: aggregated table, comparison plot and confusion matrices."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from config import TABLES, FIGURES

m = pd.read_csv(TABLES / "fold_metrics.csv")
keys = ["validation_strategy", "feature_set", "model_name", "preprocessing_config"]
vals = [c for c in m.columns if c not in keys + ["repeat_id", "fold_id"]]
a = m.groupby(keys)[vals].agg(["mean", "std"])
a.columns = ["_".join(c) for c in a.columns]
a["n_folds"] = m.groupby(keys).size()
a = a.reset_index()
a.to_csv(TABLES / "compare_cv_results.csv", index=False)
best = a.loc[a.groupby(["validation_strategy", "feature_set"]).macro_f1_mean.idxmax()]
best.to_csv(TABLES / "best_configurations.csv", index=False)

fig, ax = plt.subplots(2, 1, figsize=(13, 10), sharey=True)
for x, fs in zip(ax, ["full", "leakage_controlled"]):
    p = a[a.feature_set == fs].pivot(index=["model_name", "preprocessing_config"],
                                     columns="validation_strategy", values="macro_f1_mean")
    p.plot.bar(ax=x, width=.8); x.set_title(f"Mean macro-F1, feature set: {fs}"); x.set_xlabel("")
    x.set_xticklabels([f"{i}\n{j}" for i, j in p.index], rotation=90, fontsize=7)
plt.tight_layout(); plt.savefig(FIGURES / "cv_results_comparison.png", dpi=150); plt.close()

pred = pd.read_csv(TABLES / "fold_predictions.csv", usecols=keys + ["y_true", "y_pred"])
order = ["stratified", "temporal", "group_sensor", "group_zone"]
fig, ax = plt.subplots(2, 4, figsize=(20, 10))
for i, fs in enumerate(["full", "leakage_controlled"]):
    for j, s in enumerate(order):
        b = best[(best.validation_strategy == s) & (best.feature_set == fs)].iloc[0]
        p = pred.merge(b[keys].to_frame().T, on=keys)
        ConfusionMatrixDisplay.from_predictions(p.y_true, p.y_pred, normalize="true", values_format=".2f",
                                                ax=ax[i, j], colorbar=False, xticks_rotation=45)
        ax[i, j].set_title(f"{s} | {fs}\n{b.model_name} {b.preprocessing_config}", fontsize=9)
plt.tight_layout(); plt.savefig(FIGURES / "confusion_matrix.png", dpi=130); plt.close()
