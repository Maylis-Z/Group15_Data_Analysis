"""Steps 5 to 8: development/gap/test, stratified, temporal and group splits, with leakage checks."""
import json
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit
from config import DATA, SEED

TEST_FRACTION, GAP, TARGET = 0.15, 48, "environmental_condition"
df = pd.read_csv(DATA / "data_clean.csv", parse_dates=["timestamp"])
meta = pd.read_csv(DATA / "data_metadata.csv")
assert df.timestamp.is_monotonic_increasing and (df.timestamp.diff().dropna() == pd.Timedelta("30min")).all()
df = df.merge(meta, on="row_id")
version = json.loads((DATA / "dataset_manifest.json").read_text())["source_sha256"]

def dump(name, obj):
    (DATA / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
ids = lambda x: x.row_id.tolist()

# ---- Step 5
n_test = int(len(df) * TEST_FRACTION)
dev, gap, test = df.iloc[:-n_test - GAP], df.iloc[-n_test - GAP:-n_test], df.iloc[-n_test:]
parts = {"development": dev, "gap": gap, "test": test}
for (name, p), f in zip(parts.items(), ["dev_index.csv", "gap_index.csv", "test_index.csv"]):
    p[["row_id", "timestamp"]].assign(partition=name).to_csv(DATA / f, index=False)
dump("split_summary.json", dict(rule="chronological; last 15% = final test, preceded by 48-row (24 h) gap",
     gap_rows=GAP, dataset_sha256=version,
     partitions={k: dict(n=len(v), start=str(v.timestamp.min()), end=str(v.timestamp.max()),
                         class_counts=v[TARGET].value_counts().to_dict()) for k, v in parts.items()}))

counts, checks = [], []
def count(tag, rep, fold, split, part):
    for c, n in part[TARGET].value_counts().items():
        counts.append(dict(tag=tag, repeat_id=rep, fold_id=fold, split=split, **{"class": c},
                           count=n, proportion=n / len(part)))
def check(name, ok):
    checks.append(dict(check=name, passed=bool(ok)))
    assert ok, name

check("partitions disjoint", len(set(dev.row_id) | set(gap.row_id) | set(test.row_id)) == len(df)
      and len(dev) + len(gap) + len(test) == len(df))

# ---- Step 6 (10x3 for Step 6, 5x1 for the Step 11 comparison)
def stratified(n_splits, seeds, stem, tag):
    rows, js = [], []
    for rep, seed in enumerate(seeds, 1):
        seen = []
        for fold, (tr, va) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed)
                                        .split(dev, dev[TARGET]), 1):
            a, b = dev.iloc[tr], dev.iloc[va]
            assert not set(a.row_id) & set(b.row_id)
            seen += ids(b)
            for s, p in (("train", a), ("validation", b)):
                rows.append(p[["row_id"]].assign(repeat_id=rep, fold_id=fold, split=s))
                count(tag, rep, fold, s, p)
            js.append(dict(repeat_id=rep, fold_id=fold, train_row_ids=ids(a), validation_row_ids=ids(b)))
        check(f"{tag} repeat {rep}: each dev row validated once", sorted(seen) == ids(dev))
    pd.concat(rows)[["repeat_id", "fold_id", "row_id", "split"]].to_csv(DATA / f"{stem}.csv", index=False)
    dump(f"{stem}.json", js)

stratified(10, [SEED, SEED + 1, SEED + 2], "splits_stratified", "stratified10x3")
stratified(5, [SEED], "splits_stratified_5fold", "stratified5")
dump("stratified_cv_config.json", dict(step6=dict(n_splits=10, n_repeats=3, seeds=[SEED, SEED + 1, SEED + 2]),
     step11=dict(n_splits=5, n_repeats=1, seeds=[SEED]), target=TARGET, dataset_sha256=version))

# ---- Step 7
rows, js, summary = [], [], []
for fold, (tr, va) in enumerate(TimeSeriesSplit(5, gap=GAP).split(dev), 1):
    a, g, b = dev.iloc[tr], dev.iloc[tr[-1] + 1:va[0]], dev.iloc[va]
    check(f"temporal fold {fold}: order and gap", a.timestamp.max() < b.timestamp.min() and len(g) == GAP)
    for s, p in (("train", a), ("gap", g), ("validation", b)):
        rows.append(p[["row_id", "timestamp"]].assign(fold_id=fold, split=s))
        summary.append(dict(fold_id=fold, split=s, n=len(p), start=p.timestamp.min(), end=p.timestamp.max()))
        count("temporal", 1, fold, s, p)
    js.append(dict(fold_id=fold, train_row_ids=ids(a), gap_row_ids=ids(g), validation_row_ids=ids(b)))
pd.concat(rows)[["fold_id", "row_id", "timestamp", "split"]].to_csv(DATA / "splits_temporal.csv", index=False)
pd.DataFrame(summary).to_csv(DATA / "temporal_fold_summary.csv", index=False)
dump("splits_temporal.json", js)
dump("temporal_cv_config.json", dict(n_splits=5, gap=GAP, timestamp_column="timestamp",
     ordering="ascending timestamp, expanding window", dataset_sha256=version))

# ---- Step 8
rows, js = [], []
for col, tag in (("sensor_node_id", "group_sensor"), ("field_zone", "group_zone")):
    for fold, (tr, va) in enumerate(GroupKFold(5).split(dev, groups=dev[col]), 1):
        a, b = dev.iloc[tr], dev.iloc[va]
        check(f"{tag} fold {fold}: groups disjoint", not set(a[col]) & set(b[col]))
        for s, p in (("train", a), ("validation", b)):
            rows.append(p[["row_id"]].assign(grouping=col, fold_id=fold, group_id=p[col], split=s))
            count(tag, 1, fold, s, p)
        js.append(dict(grouping=col, fold_id=fold, train_group_ids=sorted(a[col].unique().tolist()),
                       validation_group_ids=sorted(b[col].unique().tolist()),
                       train_row_ids=ids(a), validation_row_ids=ids(b)))
pd.concat(rows)[["grouping", "fold_id", "row_id", "group_id", "split"]].to_csv(DATA / "splits_spatial.csv", index=False)
dump("splits_spatial.json", js)
dump("spatial_cv_config.json", dict(n_splits=5, grouping_columns=["sensor_node_id", "field_zone"],
     interpretation="unseen IDs / zone labels only, see spatial_group_decision.md", dataset_sha256=version))

c = pd.DataFrame(counts)
for tag, f in (("stratified10x3", "stratified_class_counts.csv"), ("temporal", "temporal_class_counts.csv"),
               ("stratified5", "stratified5_class_counts.csv"), ("group_sensor", "group_sensor_class_counts.csv"),
               ("group_zone", "group_zone_class_counts.csv")):
    c[c.tag == tag].drop(columns="tag").to_csv(DATA / f, index=False)
pd.DataFrame(checks).to_csv(DATA / "leakage_checks.csv", index=False)
print(len(dev), len(gap), len(test), "checks passed:", len(checks))
print(pd.DataFrame(summary).to_string(index=False))
