"""Steps 9 and 11: all preprocessing is inside a Pipeline fitted on each fold's training rows.
Resumable: one file per experiment in Results/Tables/parts. The final test set is never loaded into a fold."""
import json
import time
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from config import DATA, TABLES, SEED
from temporal_features import columns

TARGET = "environmental_condition"
CATS = ["crop_type", "growth_stage", "sensor_status"]

class Clip(BaseEstimator, TransformerMixin):
    """Winsorise to the 1st-99th percentiles learned on the training rows."""
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(np.asarray(X, float), [1, 99], axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)

MODELS = {
    "LogReg": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=15),
    "RandomForest": lambda: RandomForestClassifier(100, class_weight="balanced", random_state=SEED, n_jobs=-1),
    "LightGBM": lambda: LGBMClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, verbose=-1),
}
# name: (scaler, clip, engineered features, imputer strategy)
BASE = (None, False, False, "median")
def configs(model):
    if model in ("LogReg", "KNN"):   # scale-sensitive: C4/C5 are compared with C3_standard
        s = StandardScaler
        return {"C1_basic": BASE, "C3_standard": (s, False, False, "median"),
                "C3_robust": (RobustScaler, False, False, "median"), "C4_clip": (s, True, False, "median"),
                "C5_features": (s, False, True, "median"), "C2_C5_mean_impute": (s, False, True, "mean")}
    return {"C1_basic": BASE, "C4_clip": (None, True, False, "median"),
            "C5_features": (None, False, True, "median"), "C2_C5_mean_impute": (None, False, True, "mean")}

df = pd.read_csv(DATA / "data_clean.csv")
feats = pd.read_csv(DATA / "temporal_features.csv")
full = df.merge(feats, on="row_id")
assert (full.row_id == np.arange(len(full))).all()
sets = json.loads((DATA / "dataset_manifest.json").read_text())["feature_sets"]
test_ids = set(pd.read_csv(DATA / "test_index.csv").row_id)

folds = []
for name, f in (("stratified", "splits_stratified_5fold.json"), ("temporal", "splits_temporal.json")):
    for x in json.loads((DATA / f).read_text()):
        folds.append((name, x["fold_id"], x["train_row_ids"], x["validation_row_ids"]))
for x in json.loads((DATA / "splits_spatial.json").read_text()):
    name = "group_sensor" if x["grouping"] == "sensor_node_id" else "group_zone"
    folds.append((name, x["fold_id"], x["train_row_ids"], x["validation_row_ids"]))
for _, _, tr, va in folds:
    assert not test_ids & (set(tr) | set(va)) and not set(tr) & set(va)
CLASSES = sorted(df[TARGET].unique())

def run(model, cfg, fs):
    scaler, clip, eng, imp = configs(model)[cfg]
    cols = list(sets[fs]) + (columns(fs, feats.columns) if eng else [])
    num = [c for c in cols if c not in CATS]
    steps = [("impute", SimpleImputer(strategy=imp))] + ([("clip", Clip())] if clip else []) \
            + ([("scale", scaler())] if scaler else [])
    metrics, preds = [], []
    for strategy, fold, tr, va in folds:
        pipe = Pipeline([("prep", ColumnTransformer([("num", Pipeline(steps), num),
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                         [c for c in cols if c in CATS])])), ("model", MODELS[model]())])
        a, b = full.iloc[tr], full.iloc[va]
        t = time.perf_counter(); pipe.fit(a[cols], a[TARGET]); fit_t = time.perf_counter() - t
        t = time.perf_counter(); proba = pipe.predict_proba(b[cols]); inf_t = time.perf_counter() - t
        assert list(pipe.classes_) == CLASSES
        y, p = b[TARGET].to_numpy(), np.array(CLASSES)[proba.argmax(1)]
        key = dict(validation_strategy=strategy, repeat_id=1, fold_id=fold, model_name=model,
                   preprocessing_config=cfg, feature_set=fs)
        m = dict(key, accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
                 weighted_f1=f1_score(y, p, average="weighted"), balanced_accuracy=balanced_accuracy_score(y, p),
                 train_time_s=fit_t, inference_time_s=inf_t)
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
        for i, c in enumerate(CLASSES):
            m.update({f"precision_{c}": pr[i], f"recall_{c}": rc[i], f"f1_{c}": f1[i]})
        metrics.append(m)
        preds.append(pd.DataFrame(dict(row_id=b.row_id.to_numpy(), y_true=y, y_pred=p,
                     **{f"proba_{c}": proba[:, i] for i, c in enumerate(CLASSES)}, **key)))
    return pd.DataFrame(metrics), pd.concat(preds)

if __name__ == "__main__":
    parts = TABLES / "parts"; parts.mkdir(parents=True, exist_ok=True)
    start = time.time()
    todo = [(m, c, f) for m in MODELS for c in configs(m) for f in sets]
    for m, c, f in todo:
        stem = parts / f"{m}__{c}__{f}"
        if stem.with_suffix(".metrics.csv").exists():
            continue
        if time.time() - start > 200:
            print("time budget reached, run again to resume"); break
        met, pre = run(m, c, f)
        pre.to_csv(stem.with_suffix(".preds.csv"), index=False, float_format="%.4f")
        met.to_csv(stem.with_suffix(".metrics.csv"), index=False)
    done = len(list(parts.glob("*.metrics.csv")))
    print(done, "/", len(todo))
    if done == len(todo):
        for kind, out in (("metrics", "fold_metrics.csv"), ("preds", "fold_predictions.csv")):
            pd.concat(pd.read_csv(p) for p in sorted(parts.glob(f"*.{kind}.csv"))).to_csv(TABLES / out, index=False)
        (DATA / "experiment_config.json").write_text(json.dumps(dict(seed=SEED, classes=CLASSES,
            models={k: str(v()) for k, v in MODELS.items()},
            configs={m: {c: dict(scaler=v[0].__name__ if v[0] else None, clip_1_99=v[1], engineered_features=v[2], imputer=v[3])
                         for c, v in configs(m).items()} for m in MODELS}), indent=1))
