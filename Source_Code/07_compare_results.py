"""Step 11.3: aggregated table, comparison plot and confusion matrices."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from config import TABLES, FIGURES


# 1. Load cross-validation results
m = pd.read_csv(TABLES / "fold_metrics.csv")

keys = [
    "validation_strategy",
    "feature_set",
    "model_name",
    "preprocessing_config"
]

required_models = {"DecisionTree", "RandomForest"}
required_features = {"full", "leakage_controlled"}
required_strategies = {
    "stratified", "temporal", "group_sensor", "group_zone"
}

assert required_models.issubset(set(m["model_name"])), \
    "Missing Decision Tree or Random Forest results."

assert set(m["feature_set"]) == required_features, \
    "Missing feature-set results."

assert set(m["validation_strategy"]) == required_strategies, \
    "Missing validation strategy results."


# 2. Aggregate metrics
vals = [
    c for c in m.columns
    if c not in keys + ["repeat_id", "fold_id"]
]

a = m.groupby(keys)[vals].agg(["mean", "std"])

a.columns = ["_".join(c) for c in a.columns]

a["n_folds"] = m.groupby(keys).size()

a = a.reset_index()

a.to_csv(TABLES / "compare_cv_results.csv", index=False)


# 2b. Effect of ONE change at a time: each configuration against its correct reference (same folds)
REFERENCE = {"C1_balanced_weights": "C1_basic", "C4_clip": "C1_basic",
             "C5_features": "C1_basic", "C2_C5_mean_impute": "C5_features"}
idx = ["validation_strategy", "feature_set", "model_name", "repeat_id", "fold_id"]
wide = m.pivot(index=idx, columns="preprocessing_config", values=["macro_f1", "balanced_accuracy"])
effects = []
for cfg, ref in REFERENCE.items():
    delta = pd.DataFrame({f"delta_{x}": wide[(x, cfg)] - wide[(x, ref)]
                          for x in ("macro_f1", "balanced_accuracy")})
    g = delta.groupby(level=idx[:3]).agg(["mean", "std"])
    g.columns = ["_".join(c) for c in g.columns]
    effects.append(g.reset_index().assign(configuration=cfg, reference=ref))
pd.concat(effects).to_csv(TABLES / "preprocessing_effects.csv", index=False)


# 3. Select the best configuration using macro-F1
best = a.loc[
    a.groupby(
        ["validation_strategy", "feature_set"]
    )["macro_f1_mean"].idxmax()
].copy()

best.to_csv(TABLES / "best_configurations.csv", index=False)


# 4. Plot macro-F1 comparison
fig, ax = plt.subplots(2, 1, figsize=(13, 10), sharey=True)

for x, fs in zip(ax, ["full", "leakage_controlled"]):

    p = a[a.feature_set == fs].pivot(
        index=["model_name", "preprocessing_config"],
        columns="validation_strategy",
        values="macro_f1_mean"
    )

    p.plot.bar(ax=x, width=0.8)

    x.set_title(f"Mean macro-F1, feature set: {fs}")
    x.set_xlabel("")
    x.set_xticklabels(
        [f"{i}\n{j}" for i, j in p.index],
        rotation=90,
        fontsize=7
    )

plt.tight_layout()
plt.savefig(FIGURES / "cv_results_comparison.png", dpi=150)
plt.close()


# 5. Load fold predictions
pred = pd.read_csv(
    TABLES / "fold_predictions.csv",
    usecols=keys + ["y_true", "y_pred"]
)

order = [
    "stratified",
    "temporal",
    "group_sensor",
    "group_zone"
]


# 6. Confusion matrices for the best configurations
fig, ax = plt.subplots(2, 4, figsize=(20, 10))

for i, fs in enumerate(["full", "leakage_controlled"]):

    for j, s in enumerate(order):

        b = best[
            (best.validation_strategy == s) &
            (best.feature_set == fs)
        ].iloc[0]

        p = pred[
            (pred["validation_strategy"] == s) &
            (pred["feature_set"] == fs) &
            (pred["model_name"] == b["model_name"]) &
            (pred["preprocessing_config"] == b["preprocessing_config"])
        ]

        assert not p.empty, f"Missing predictions for {s}, {fs}"

        ConfusionMatrixDisplay.from_predictions(
            p.y_true,
            p.y_pred,
            normalize="true",
            values_format=".2f",
            ax=ax[i, j],
            colorbar=False,
            xticks_rotation=45
        )

        ax[i, j].set_title(
            f"{s} | {fs}\n{b.model_name} {b.preprocessing_config}",
            fontsize=9
        )

plt.tight_layout()
plt.savefig(FIGURES / "confusion_matrix.png", dpi=130)
plt.close()


# 7. Compare full and leakage-controlled feature sets
d = a.pivot(
    index=[
        "validation_strategy",
        "model_name",
        "preprocessing_config"
    ],
    columns="feature_set",
    values=[
        "macro_f1_mean",
        "balanced_accuracy_mean"
    ]
)

d.columns = [f"{v}_{f}" for v, f in d.columns]

for x in ("macro_f1", "balanced_accuracy"):
    d[f"{x}_drop"] = (
        d[f"{x}_mean_full"] -
        d[f"{x}_mean_leakage_controlled"]
    )

d.reset_index().to_csv(
    TABLES / "feature_set_contribution.csv",
    index=False
)


# 8. Confusion matrices using the same C1 configuration
for s in order:

    fig, ax = plt.subplots(2, 2, figsize=(12, 11))

    for i, model in enumerate(["DecisionTree", "RandomForest"]):

        for j, fs in enumerate(["full", "leakage_controlled"]):

            p = pred[
                (pred.validation_strategy == s) &
                (pred.feature_set == fs) &
                (pred.model_name == model) &
                (pred.preprocessing_config == "C1_basic")
            ]

            assert not p.empty, \
                f"Missing C1 predictions: {model}, {fs}, {s}"

            ConfusionMatrixDisplay.from_predictions(
                p.y_true,
                p.y_pred,
                normalize="true",
                values_format=".2f",
                ax=ax[i, j],
                colorbar=False,
                xticks_rotation=45
            )

            ax[i, j].set_title(
                f"{model} C1 | {fs} | {s}",
                fontsize=9
            )

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"confusion_matrix_same_config_{s}.png",
        dpi=130
    )

    plt.close()


print("Comparison tables and confusion matrices generated successfully.")