from pathlib import Path

import pandas as pd

# Repository root (Windows)
projectDir = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project")

splitPaths = {
    "MemMal-D2024": projectDir / "MemMal 2024" / "splits" / "split.csv",
    "Droidware": projectDir / "Droidware" / "splits" / "split.csv",
    "LAMDA": projectDir / "LAMDA" / "splits" / "split.csv",
    "VirusTotal-Quark-K5": projectDir / "virusTotalQuark" / "splits" / "split.csv",
    "EMBER2024": projectDir / "EMBER 2024" / "splits" / "split.csv",
}

expectedRows = { "MemMal-D2024": 57600, "Droidware": 265423, "LAMDA": 464986,  "VirusTotal-Quark-K5": 38302, "EMBER2024": 64000,}

required = ["row_id", "dataset", "split", "label"]
validSplits = {"train", "validation", "test"}

parts = []

print("COMBINING FINAL CHECKPOINT SPLIT FILES")
print("=" * 68)

for datasetName, path in splitPaths.items():
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find {datasetName} split file: {path}")

    # IDs are strings so identifiers and leading zeroes are retained.
    frame = pd.read_csv(path, dtype={"row_id": "string", "dataset": "string", "split": "string"})
    missing = [col for col in required if col not in frame.columns]

    if missing:
        raise ValueError(f"{path} lacks columns: {missing}")
    frame = frame[required].copy()
    for col in ["row_id", "dataset", "split"]:
        frame[col] = frame[col].str.strip()
        if frame[col].isna().any() or frame[col].eq("").any():
            raise ValueError(f"Blank {col} in {path}")
    if not frame["dataset"].eq(datasetName).all():
        actual = frame["dataset"].value_counts().to_dict()
        raise ValueError(f"Dataset name mismatch in {path}: {actual}; expected {datasetName}")
    if not frame["split"].isin(validSplits).all():
        raise ValueError(f"Invalid split names in {path}")
    if set(frame["split"]) != validSplits:
        raise ValueError(f"Missing a split for {datasetName}")

    numericLabels = pd.to_numeric(frame["label"], errors="coerce")
    if numericLabels.isna().any() or not numericLabels.isin([0, 1]).all():
        raise ValueError(f"Invalid labels in {path}: expected only 0 and 1")
    frame["label"] = numericLabels.astype("int8")

    if frame["row_id"].duplicated().any():
        raise ValueError(f"Repeated row IDs inside {datasetName}")
    if len(frame) != expectedRows[datasetName]:
        raise ValueError(
            f"Unexpected rows in {datasetName}: {len(frame):,} "
            f"(expected {expectedRows[datasetName]:,})"
        )
    print(f"{datasetName}: {len(frame):,} rows")
    parts.append(frame)

combined = pd.concat(parts, ignore_index=True)

if combined["row_id"].duplicated().any():
    repeated = combined.loc[combined["row_id"].duplicated(keep=False), ["row_id", "dataset"]].head(10)
    raise ValueError(f"Row IDs repeat ACROSS datasets:\n{repeated.to_string(index=False)}")

assert len(combined) == sum(expectedRows.values())

summary = (
    combined.groupby(["dataset", "split"], sort=False)
    .agg(rows=("label", "size"), malware=("label", "sum"))
    .reset_index()
)

summary["benign"] = summary["rows"] - summary["malware"]
summary["malware_pct"] = (summary["malware"] / summary["rows"] * 100).round(2)

# Final summary of combined split counts
print("\nFINAL CHECKPOINT SPLIT COUNTS")
print(summary.to_string(index=False))
print(f"\nTotal rows: {len(combined):,}")

print(f"Unique row IDs: {combined['row_id'].nunique():,}")
print(f"Datasets: {combined['dataset'].nunique()}")

output = projectDir / "split.csv"
combined.to_csv(output, index=False)
summary.to_csv(projectDir / "combined_split_summary.csv", index=False)

print(f"\nSaved: {output}")
print(f"Saved: {projectDir / 'combined_split_summary.csv'}")
print("No original dataset or partition files were modified.")
