import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DEFAULT_DIR = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project\virusTotalQuark")
SEED = 4371

DATASET = "VirusTotal-Quark-K5"
# These are the features that the model expects. They are all numeric and do not leak the label.
FEATURE_CANDIDATES = [
    "LenDescription", "LenWhatsNew", "ReviewsAverage", "LenTitle",
    "net", "intent", "bluetooth", "app", "provider", "speech", "nfc",  "media", "hardware", "google", "os", "CALENDAR", "CAMERA",
    "CONTACTS", "LOCATION", "MICROPHONE", "PHONE", "SENSORS", "SMS","STORAGE", "FourStarRatings", "ThreeStarRatings", "FiveStarRatings",
    "OneStarRatings", "TwoStarRatings", "paid", "file_size", "max_downloads_log", "days_since_last_update", "certificate_life_days",
    "file_duration_days",
]
# Forbid features that are not allowed in the model, even if they are numeric. These are either metadata or features that leak the label.
BANNED = {
    "status", "verdict", "malicious_count", "undetected_count", "aggregated_risk_score", "weighted_conf_sum", "threat_level",
    "times_submitted", "permission_n", "avg_weight",
    "pkgname", "Unnamed: 0", "isSpamming", "DevRegisteredDomain",
    "developer_email", "privacy_policy_link", "developer_address", "developer_website", "CurrentVersion", "Genre", "ContentRating",
    "AndroidVersion", "DeveloperCategory", "LastUpdated",  "lowest_android_version", "highest_android_version",
}

def main():
    # Parse command-line arguments for input and output paths
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_DIR / "val_dataset_t5.csv")

    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.input
    output_dir = args.output or (input_path.parent / "splits")
    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names after whitespace cleanup")
    if "status" not in df or "verdict" not in df:
        raise ValueError("Missing status or verdict; inspect source schema")

    y = pd.to_numeric(df["status"], errors="coerce")
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("status must contain only binary labels 0 and 1")
    df["label"] = y.astype("int8")

    verdict_map = df["verdict"].astype(str).str.strip().str.lower().map({
        "benign": 0, "malicious": 1
    })
    if verdict_map.isna().any() or not (verdict_map == df["label"]).all():
        raise ValueError("status/verdict mismatch; do not proceed")

    if "malicious_count" in df:
        counts = pd.to_numeric(df["malicious_count"], errors="coerce")
        if counts.isna().any():
            raise ValueError("malicious_count cannot be checked")
        violations = int(((counts >= 5).astype(int) != df["label"]).sum())

        print(f"k=5 antivirus-threshold/label disagreements: {violations:,}")
        if violations:
            print("WARNING: source labels are not strictly equivalent to malicious_count >= 5")

    features = [f for f in FEATURE_CANDIDATES if f in df.columns]
    missing_features = sorted(set(FEATURE_CANDIDATES) - set(features))

    if missing_features:
        raise ValueError(f"Expected model columns missing: {missing_features}")
    if len(features) != len(set(features)) or set(features) & BANNED:
        raise ValueError("Unsafe or repeated feature in model allowlist")

    X = df[features].apply(pd.to_numeric, errors="coerce")

    nonnumeric_source = [c for c in features if X[c].isna().sum() > df[c].isna().sum()]

    if nonnumeric_source:
        raise ValueError(f"Non-numeric values in selected features: {nonnumeric_source}")
    if np.isinf(X.to_numpy(dtype=np.float64)).any():
        raise ValueError("Infinite values in selected features")
    all_empty = X.columns[X.isna().all()].tolist()
    if all_empty:
        raise ValueError(f"All-missing selected features: {all_empty}")

    df["row_id"] = [f"vtqk_{i:07d}" for i in range(len(df))]
    print(f"Rows: {len(df):,}; model features: {len(features)}")
    print(f"Original classes: {df['label'].value_counts().sort_index().to_dict()}")

    print(f"Missing model cells: {int(X.isna().sum().sum()):,}")
    print(f"Missing feature columns: {X.columns[X.isna().any()].tolist()}")

    if "pkgname" in df:
        pkg = df["pkgname"].astype("string")
        print(f"Missing package names: {int(pkg.isna().sum()):,}")

        print(f"Repeated package names: {int(pkg.dropna().duplicated().sum()):,}")

    feature_hash = pd.util.hash_pandas_object(X, index=False)
    df["feature_group"] = feature_hash.to_numpy(dtype=np.uint64)
    duplicated_features = int(X.duplicated().sum())
    conflicting = int(df.groupby("feature_group")["label"].nunique().gt(1).sum())
    #
    print(f"Repeated model-feature rows retained: {duplicated_features:,}")
    print(f"Conflicting-label model-feature groups retained: {conflicting:,}")

    print(f"Unique model-feature groups: {df['feature_group'].nunique():,}")

    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold_id = np.full(len(df), -1, dtype=np.int16)
    for fold, (_, holdout_idx) in enumerate(
        splitter.split(X=np.zeros((len(df), 1)), y=df["label"], groups=df["feature_group"])
    ):
        fold_id[holdout_idx] = fold
    if (fold_id < 0).any():
        raise RuntimeError("Some rows were not allocated to any fold")
    df["split"] = np.select(
        [fold_id < 14, fold_id < 17], ["train", "validation"], default="test"
    )

    ordered_splits = ("train", "validation", "test")

    print("\nLEAKAGE CHECK")

    for i, left in enumerate(ordered_splits):
        for right in ordered_splits[i + 1:]:

            a, b = df[df["split"] == left], df[df["split"] == right]
            shared_groups = len(set(a["feature_group"]) & set(b["feature_group"]))
            shared_ids = len(set(a["row_id"]) & set(b["row_id"]))
            print(f"{left} vs {right}: shared feature groups={shared_groups}, row IDs={shared_ids}")
            if shared_groups or shared_ids:
                raise AssertionError("Split overlap detected")

    is_train = df["split"] == "train"
    medians = X.loc[is_train].median(numeric_only=True)
    if medians.isna().any():
        raise RuntimeError("Some columns have no nonmissing observations in training")
    X_filled = X.fillna(medians)
    if X_filled.isna().any().any():
        raise AssertionError("Unfilled missing feature values")
    if not np.isfinite(X_filled.to_numpy(dtype=np.float64)).all():
        raise AssertionError("Non-finite imputed features")

    transformed_hash = pd.util.hash_pandas_object(X_filled, index=False)
    df["transformed_group"] = transformed_hash.to_numpy(dtype=np.uint64)
    collisions = df.groupby("transformed_group")["split"].nunique().gt(1).sum()

    print(f"Post-imputation feature groups crossing partitions: {int(collisions):,}")
    if collisions:
        raise RuntimeError(
            "Imputation created identical feature vectors in different splits. "
            "Use missing-indicator features or regroup on the imputed representation "
            "before freezing the partitions."
        )

    if df["row_id"].duplicated().any():
        raise AssertionError("Duplicate row IDs")
    summary_rows = []
    for name in ordered_splits:

        part = df[df["split"] == name]
        benign = int((part["label"] == 0).sum())
        malware = int((part["label"] == 1).sum())
        summary_rows.append({ "dataset": DATASET, "split": name, "rows": len(part),
            "percentage": round(100 * len(part) / len(df), 2),
            "benign": benign, "malware": malware,
            "malware_percentage": round(100 * malware / len(part), 2)
        })

    summary = pd.DataFrame(summary_rows)
    print("\nFINAL SPLIT COUNTS")

    print(summary.to_string(index=False))
# Output the split files and a manifest for downstream use. The manifest is used to verify that the correct rows are loaded for each split.
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ordered_splits:
        mask = df["split"] == name
        model = X_filled.loc[mask, features].copy()

        model.insert(0, "row_id", df.loc[mask, "row_id"].to_numpy())
        model["label"] = df.loc[mask, "label"].to_numpy(dtype=np.int8)

        model.to_csv(output_dir / f"{name}.csv", index=False)

    checkpoint = df[["row_id", "split", "label"]].copy()
    checkpoint.insert(1, "dataset", DATASET)
    checkpoint.to_csv(output_dir / "split.csv", index=False)

    summary.to_csv(output_dir / "split_summary.csv", index=False)
    manifest = df[["row_id", "split", "label", "feature_group", "transformed_group"]].copy()
    if "pkgname" in df:
        manifest.insert(1, "pkgname", df["pkgname"].to_numpy())
    if "Unnamed: 0" in df:
        manifest["source_index"] = df["Unnamed: 0"].to_numpy()
    manifest.to_csv(output_dir / "split_manifest.csv", index=False)

    pd.DataFrame({"feature": features}).to_csv(output_dir / "feature_columns.csv", index=False)

    pd.DataFrame({"feature": medians.index, "median_train": medians.values}).to_csv(output_dir / "imputation_medians.csv", index=False)
# Summarize the saved files for the user.
    print("\nSaved files:")
    for p in sorted(output_dir.glob("*.csv")):

        print(f"  {p}")

if __name__ == "__main__":
    main()
