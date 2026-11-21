from pathlib import Path
import numpy as np
import pandas as pd

dataDir = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project\Droidware")
dataPath = dataDir / "Droidware_Android_Malware_Dataset.csv"
outputDir = dataDir / "splits"
SEED = 4371
DATASET = "Droidware"
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
LABEL = "Label"
SHA = "Sha256"

def main():
    if not dataPath.is_file():
        raise FileNotFoundError(f"Missing input CSV: {dataPath}")
    df = pd.read_csv(dataPath, low_memory=False)
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate CSV column names after stripping whitespace")
    for col in (LABEL, SHA):
        if col not in df:
            raise ValueError(f"Required column missing: {col}")
    if df[LABEL].isna().any() or not set(df[LABEL].unique()).issubset({0, 1}):
        raise ValueError("Label must contain only numeric 0 and 1, with no missing values")
    df[LABEL] = df[LABEL].astype(np.int8)
    if df[SHA].isna().any() or df[SHA].astype(str).str.strip().eq("").any():
        raise ValueError("Missing or blank SHA256 values; inspect before splitting")

    excluded = {LABEL, SHA}

    excluded.update(c for c in df if c.lower().startswith("unnamed:"))
    features = [c for c in df if c not in excluded]
    if len(features) != 68:
        print(f"WARNING: expected 68 features from audit, detected {len(features)}")
    nonnumeric = df[features].select_dtypes(exclude=np.number).columns.tolist()
    if nonnumeric:
        raise ValueError(f"Non-numeric candidate features: {nonnumeric}")
    if df[features].isna().any().any() or not np.isfinite(df[features].to_numpy(dtype=np.float64)).all():
        raise ValueError("Missing/infinite feature values detected")

    print(f"Original rows: {len(df):,}; numeric features: {len(features)}")
    print("Labels:", df[LABEL].value_counts().sort_index().to_dict())

    print("Repeated SHA256 rows:", int(df[SHA].duplicated().sum()))

    if df[SHA].duplicated().any():
        raise ValueError("Repeated SHA256 detected. Build connected feature/SHA groups before splitting.")

    featureHash = pd.util.hash_pandas_object(df[features], index=False)
    df["feature_group"] = featureHash.to_numpy(dtype=np.uint64)
    conflictGroups = int(df.groupby("feature_group")[LABEL].nunique().gt(1).sum())
    duplicates = int(df.duplicated(subset=features).sum())

    print(f"Repeated feature rows retained: {duplicates:,}")
    print(f"Conflicting-label feature groups retained: {conflictGroups:,}")
    print(f"Number of unique feature groups: {df['feature_group'].nunique():,}")

    groups = (df.groupby("feature_group", sort=False)[LABEL]
                .agg(rows="size", malware="sum").reset_index())
    groups["benign"] = groups["rows"] - groups["malware"]

    n = len(df)
    classTotals = np.array([(df[LABEL] == 0).sum(), (df[LABEL] == 1).sum()], dtype=float)
    target = np.array([RATIOS[s] for s in RATIOS])
    targetCounts = target * n
    targetClasses = target[:, None] * classTotals[None, :]
    assignedCounts = np.zeros(3, dtype=float)
    assignedClasses = np.zeros((3, 2), dtype=float)
    rng = np.random.default_rng(SEED)

    groups["tie"] = rng.random(len(groups))
    groups = groups.sort_values(["rows", "tie"], ascending=[False, True]).reset_index(drop=True)
    names = list(RATIOS)
    chosen = np.empty(len(groups), dtype=np.int8)

    for i, g in enumerate(groups.itertuples(index=False)):
        count = float(g.rows)
        cls = np.array([float(g.benign), float(g.malware)])
        remainingClassFraction = (targetClasses - assignedClasses) / np.maximum(targetClasses, 1)
        remainingTotalFraction = (targetCounts - assignedCounts) / np.maximum(targetCounts, 1)
        weight = cls / count
        need = remainingClassFraction @ weight + 0.35 * remainingTotalFraction
        excess = np.maximum(assignedCounts + count - targetCounts, 0) / np.maximum(targetCounts, 1)
        score = need - 2.0 * excess
        j = int(np.argmax(score))
        chosen[i] = j
        assignedCounts[j] += count
        assignedClasses[j] += cls

    lookup = dict(zip(groups["feature_group"], [names[j] for j in chosen]))
    df["split"] = df["feature_group"].map(lookup)
    if df["split"].isna().any():
        raise AssertionError("Unassigned rows")
    df["row_id"] = [f"droidware_{i:07d}" for i in range(len(df))]
    df["label"] = df[LABEL].astype(np.int8)

    print("\nLEAKAGE CHECK  ")

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]

    for a, b in pairs:
        aa = df.loc[df["split"] == a]

        bb = df.loc[df["split"] == b]
        featuresOverlap = len(set(aa["feature_group"]) & set(bb["feature_group"]))
        shaOverlap = len(set(aa[SHA]) & set(bb[SHA]))
        idsOverlap = len(set(aa["row_id"]) & set(bb["row_id"]))

        print(f"{a} vs {b}: feature groups={featuresOverlap}, SHA256={shaOverlap}, row IDs={idsOverlap}")
        assert featuresOverlap == shaOverlap == idsOverlap == 0

    rows = []
    for name in names:
        subset = df.loc[df["split"] == name]
        benign = int((subset["label"] == 0).sum())
        malicious = int((subset["label"] == 1).sum())
        rows.append({"dataset": DATASET, "split": name, "rows": len(subset),
                     "percentage": round(100 * len(subset) / n, 2),
                     "benign": benign, "malware": malicious,
                     "malware_percentage": round(100 * malicious / max(len(subset), 1), 2)})
        if benign == 0 or malicious == 0:

            raise AssertionError(f"Split {name} is missing a class")
    summary = pd.DataFrame(rows)

    print("\nFINAL SPLIT COUNTS ")
    print(summary.to_string(index=False))

    assert summary["rows"].sum() == n
    assert df["row_id"].is_unique

    outputDir.mkdir(parents=True, exist_ok=True)
    modelCols = ["row_id"] + features + ["label"]
    for name in names:
        df.loc[df["split"] == name, modelCols].to_csv(outputDir / f"{name}.csv", index=False)

    df[["row_id", "split", "label"]].assign(dataset=DATASET)[
        ["row_id", "dataset", "split", "label"]
    ].to_csv(outputDir / "split.csv", index=False)

    summary.to_csv(outputDir / "split_summary.csv", index=False)
    df[["row_id", SHA, "feature_group", "label", "split"]].to_csv( outputDir / "split_manifest.csv", index=False)

    checkpoint = pd.read_csv(outputDir / "split.csv", dtype={"row_id": str})

    assert checkpoint["row_id"].is_unique and len(checkpoint) == n
    assert set(checkpoint["split"]) == set(names)
    assert checkpoint["label"].isin([0, 1]).all()

    print("\nSaved files:")

    for path in sorted(outputDir.glob("*.csv")):
        print(" ", path)

if __name__ == "__main__":
    main()
