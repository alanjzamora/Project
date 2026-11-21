import pandas as pd
import numpy as np
from pathlib import Path

dataDir = Path(
    r"C:\Users\alan\Desktop\School\Security Analytics\Project\Droidware"
)

# If necessary, specify these after inspecting column names
labelCol = None
hashCol = None

files = sorted(dataDir.rglob("*.csv"))

if not files:
    raise FileNotFoundError(f"No CSV files found in {dataDir}")

print("CSV files found:")
for path in files:
    print(path)

#Pick the correct CSV file based on name or number of files found.
matches = [
    p for p in files
    if p.name.lower() == "droidware_android_malware_dataset.csv"
]

if len(matches) == 1:
    dataPath = matches[0]
elif len(files) == 1:
    dataPath = files[0]
else:
    raise ValueError(

        "Multiple CSVs found. Set dataPath manually "
        "to the correct Droidware file."
    )

df = pd.read_csv(dataPath, low_memory=False)

print("\nDROIDWARE AUDIT")
print("=" * 65)

print(f"File: {dataPath.name}")
print(f"Rows: {len(df):,}")

print(f"Columns: {df.shape[1]}")

print("\nColumn names:")
print(df.columns.tolist())

def findColumn(candidates):
    for col in df.columns:
        if col.strip().lower() in candidates:

            return col
    return None

if labelCol is None:
    labelCol = findColumn({
        "label", "class", "target",
        "malware", "is_malware"
    })

if hashCol is None:
    hashCol = findColumn({
        "sha256", "sha_256", "sha-256",
        "file_hash", "hash"
    })

if labelCol is None:
    raise ValueError("Label column not detected.")

print(f"\nLabel column: {labelCol}")

print(f"SHA-256 column: {hashCol}")

# Metadata should not be used as model features
metadata = []

for col in df.columns:
    name = col.strip().lower()

    if (
        name.startswith("unnamed:")
        or name in {
            "id", "apk_name", "package_name", "filename",
            "file_name", "app_name", "sample_id"
        }
    ):
        metadata.append(col)

features = [
    c for c in df.columns
    if c != labelCol
    and c != hashCol
    and c not in metadata
]

print(f"Number of candidate features: {len(features)}")

# Class distribution
print("\nCLASS DISTRIBUTION")
print(df[labelCol].value_counts(dropna=False))

print("\nClass percentages:")
print( df[labelCol].value_counts( normalize=True, dropna=False).mul(100).round(2))

# Missing values
print("\n MISSING VALUES")
print(f"Total missing cells: {df.isna().sum().sum():,}")

print(f"Rows with missing values: " f"{df.isna().any(axis=1).sum():,}")

print("\n Top columns with missing values:")

print(df.isna().sum().sort_values(ascending=False).head(15))

# Duplicates
print("\nDUPLICATE ANALYSIS")

exactDup = df.duplicated().sum()
featureDup = df.duplicated(subset=features).sum()

print(f" Exact duplicate rows: {exactDup:,}")

print(f"Duplicate feature rows: {featureDup:,}")

print(  f" Feature duplication percentage: "f"{featureDup / len(df) * 100:.2f}%")

if hashCol is not None:

    duplicatedSHA = df[hashCol].duplicated().sum()

    print(f"Duplicate SHA-256 values: {duplicatedSHA:,}")
    print(f"Unique SHA-256 values: "  f"{df[hashCol].nunique():,}")

    shaConflicts = ( df.groupby(hashCol)[labelCol] .nunique(dropna=False) .gt(1) .sum())

    print(f"SHA-256 hashes with conflicting labels: "   f"{shaConflicts:,}")

# Label conflicts for identical features
print("\nFEATURE LABEL CONFLICTS")

featHash = pd.util.hash_pandas_object( df[features], index=False)

temp = pd.DataFrame({  "feature_hash": featHash,"label": df[labelCol]})

conflictingGroups = ( temp.groupby("feature_hash")["label"] .nunique(dropna=False).gt(1) .sum())

print(f"Conflicting feature groups: {conflictingGroups:,}")

# Group sizes of repeated feature vectors
groupSizes = featHash.value_counts()

print(f"Feature groups occurring more than once: " f"{(groupSizes > 1).sum():,}")

print(f"Maximum repetitions of one feature vector: " f"{groupSizes.max():,}")

# Feature quality
print("\n FEATURE QUALITY")

numeric = df[features].select_dtypes(include=np.number)

nonNumeric = [ c for c in features if c not in numeric.columns]

print(f"Numeric features: {numeric.shape[1]}")
print(f"Non-numeric features: {len(nonNumeric)}")

print(f"Non-numeric columns: {nonNumeric}")

constant = numeric.columns[
    numeric.nunique(dropna=False) <= 1
].tolist()

print(f"\nConstant numeric features: {len(constant)}")
print(constant)

infinite = np.isinf(  numeric.to_numpy(dtype=np.float64)).sum()

print(f"Infinite numeric values: {infinite:,}")

# Final summary
print("\nFINAL AUDIT SUMMARY")

print("=" * 65)

summary = pd.DataFrame([{
    "dataset": "Droidware",
    "rows": len(df),
    "features": len(features),
    "benign": int((df[labelCol] == 0).sum()),
    "malware": int((df[labelCol] == 1).sum()),
    "missing_cells": int(df.isna().sum().sum()),
    "exact_duplicates": int(exactDup),
    "feature_duplicates": int(featureDup),
    "conflicting_feature_groups": int(conflictingGroups),
    "constant_features": len(constant)
}])

print(summary.to_string(index=False))

output = dataDir / "droidware_audit_summary.csv"
summary.to_csv(output, index=False)

print(f"\nSaved to: {output}")