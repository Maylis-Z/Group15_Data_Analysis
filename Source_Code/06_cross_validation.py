
"""
Steps 9 and 11:
All preprocessing is inside a Pipeline fitted on each fold's training rows.

Resumable: one file per experiment in Results/Tables/parts.
The final test set is never loaded into a fold.
"""

import json
import time

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from config import DATA, TABLES, SEED
from temporal_features import columns


TARGET = "environmental_condition"
CATS = ["crop_type", "growth_stage", "sensor_status"]


class Clip(BaseEstimator, TransformerMixin):
    """Winsorise to the 1st-99th percentiles learned on training rows."""

    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(
            np.asarray(X, float), [1, 99], axis=0
        )
        return self

    def transform(self, X):
        return np.clip(
            np.asarray(X, float),
            self.lo_,
            self.hi_
        )


# Candidate models
MODELS = {
    "DecisionTree": lambda **kw: DecisionTreeClassifier(
        random_state=SEED, **kw
    ),

    "RandomForest": lambda **kw: RandomForestClassifier(
        100,
        random_state=SEED,
        n_jobs=-1,
        **kw
    ),
}


# Configuration:
# (scaler, clip, engineered features, imputer strategy)
# Trees do not require scaling, so C3 is not run.

BASE = (None, False, False, "median")


def configs(model):
    return {
        "C1_basic": BASE,

        "C1_balanced_weights": BASE,

        "C4_clip": (
            None, True, False, "median"
        ),

        "C5_features": (
            None, False, True, "median"
        ),

        "C2_C5_mean_impute": (
            None, False, True, "mean"
        )
    }


# Load data
df = pd.read_csv(DATA / "data_clean.csv")

feats = pd.read_csv(DATA / "temporal_features.csv")

full = df.merge(feats, on="row_id")

assert (full.row_id == np.arange(len(full))).all()

sets = json.loads(
    (DATA / "dataset_manifest.json").read_text()
)["feature_sets"]

test_ids = set(
    pd.read_csv(DATA / "test_index.csv").row_id
)


# Load validation folds
folds = []

for name, filename in (
    ("stratified", "splits_stratified_5fold.json"),
    ("temporal", "splits_temporal.json")
):
    for x in json.loads((DATA / filename).read_text()):
        folds.append((
            name,
            x["fold_id"],
            x["train_row_ids"],
            x["validation_row_ids"]
        ))


for x in json.loads(
    (DATA / "splits_spatial.json").read_text()
):
    name = (
        "group_sensor"
        if x["grouping"] == "sensor_node_id"
        else "group_zone"
    )

    folds.append((
        name,
        x["fold_id"],
        x["train_row_ids"],
        x["validation_row_ids"]
    ))


# Ensure no final test rows enter CV
for _, _, tr, va in folds:
    assert not test_ids & (set(tr) | set(va))
    assert not set(tr) & set(va)


CLASSES = sorted(df[TARGET].unique())


def run(model, cfg, fs):

    scaler, clip, eng, imp = configs(model)[cfg]

    cols = list(sets[fs]) + (
        columns(fs, feats.columns) if eng else []
    )

    num = [c for c in cols if c not in CATS]

    steps = [
        ("impute", SimpleImputer(strategy=imp))
    ]

    if clip:
        steps.append(("clip", Clip()))

    if scaler:
        steps.append(("scale", scaler()))

    metrics = []
    preds = []

    for strategy, fold, tr, va in folds:

        pipe = Pipeline([
            (
                "prep",
                ColumnTransformer([
                    (
                        "num",
                        Pipeline(steps),
                        num
                    ),
                    (
                        "cat",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False
                        ),
                        [c for c in cols if c in CATS]
                    )
                ])
            ),
            (
                "model",
                MODELS[model](
                    **(
                        {"class_weight": "balanced"}
                        if cfg == "C1_balanced_weights"
                        else {}
                    )
                )
            )
        ])

        a, b = full.iloc[tr], full.iloc[va]

        # Training
        t = time.perf_counter()
        pipe.fit(a[cols], a[TARGET])
        fit_t = time.perf_counter() - t

        # Prediction
        t = time.perf_counter()
        proba = pipe.predict_proba(b[cols])
        inf_t = time.perf_counter() - t

        assert list(pipe.classes_) == CLASSES

        y = b[TARGET].to_numpy()
        p = np.array(CLASSES)[proba.argmax(1)]

        key = dict(
            validation_strategy=strategy,
            repeat_id=1,
            fold_id=fold,
            model_name=model,
            preprocessing_config=cfg,
            feature_set=fs
        )

        # Overall metrics
        m = dict(
            key,
            accuracy=accuracy_score(y, p),
            macro_f1=f1_score(
                y, p, average="macro"
            ),
            weighted_f1=f1_score(
                y, p, average="weighted"
            ),
            balanced_accuracy=balanced_accuracy_score(y, p),
            train_time_s=fit_t,
            inference_time_s=inf_t
        )

        # Per-class metrics
        pr, rc, f1, _ = precision_recall_fscore_support(
            y,
            p,
            labels=CLASSES,
            average=None,
            zero_division=0
        )

        for i, c in enumerate(CLASSES):
            m.update({
                f"precision_{c}": pr[i],
                f"recall_{c}": rc[i],
                f"f1_{c}": f1[i]
            })

        metrics.append(m)

        # Store predictions and probabilities
        preds.append(
            pd.DataFrame(
                dict(
                    row_id=b.row_id.to_numpy(),
                    y_true=y,
                    y_pred=p,
                    **{
                        f"proba_{c}": proba[:, i]
                        for i, c in enumerate(CLASSES)
                    },
                    **key
                )
            )
        )

    return pd.DataFrame(metrics), pd.concat(preds)


# Main execution
if __name__ == "__main__":

    parts = TABLES / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    start = time.time()

    todo = [
        (m, c, f)
        for m in MODELS
        for c in configs(m)
        for f in sets
    ]

    for m, c, f in todo:

        stem = parts / f"{m}__{c}__{f}"

        if stem.with_suffix(".metrics.csv").exists():
            continue

        if time.time() - start > 200:
            print("Time budget reached. Run again to resume.")
            break

        print(f"Running: {m} | {c} | {f}")

        met, pre = run(m, c, f)

        pre.to_csv(
            stem.with_suffix(".preds.csv"),
            index=False,
            float_format="%.4f"
        )

        met.to_csv(
            stem.with_suffix(".metrics.csv"),
            index=False
        )

    done = len(list(parts.glob("*.metrics.csv")))

    print(f"Completed experiments: {done} / {len(todo)}")

    if done == len(todo):

        for kind, out in (
            ("metrics", "fold_metrics.csv"),
            ("preds", "fold_predictions.csv")
        ):

            files = sorted(parts.glob(f"*.{kind}.csv"))

            pd.concat(
                pd.read_csv(p) for p in files
            ).to_csv(
                TABLES / out,
                index=False
            )

        # Save experiment configuration
        (DATA / "experiment_config.json").write_text(
            json.dumps(
                dict(
                    seed=SEED,
                    classes=CLASSES,

                    models={
                        k: str(v())
                        for k, v in MODELS.items()
                    },

                    configs={
                        m: {
                            c: dict(
                                scaler=None,
                                class_weight=(
                                    "balanced"
                                    if c == "C1_balanced_weights"
                                    else None
                                ),
                                clip_1_99=v[1],
                                engineered_features=v[2],
                                imputer=v[3]
                            )
                            for c, v in configs(m).items()
                        }
                        for m in MODELS
                    }
                ),
                indent=1
            )
        )

        print("All cross-validation experiments completed!")

    else:
        print("Some experiments remain. Run the script again to resume.")
