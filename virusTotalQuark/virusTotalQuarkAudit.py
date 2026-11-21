#libraries
from pathlib import Path
from collections import Counter
import numpy as np

import pandas as pd

folder = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project\virusTotalQuark")
extensive_path = folder / "qk_extensive_features"
validated_path = folder / "val_dataset_t5.csv"
chunk_size = 25000

label_candidates = ["label", "class", "target", "ground_truth", "groundtruth",
                    "original_label", "malware_label", "is_malware", "malicious", "status"]
id_candidates = ["md5", "sha256", "sha1", "apk_hash", "apk_md5", "hash", "sample_id", "app_id"]

leak_terms = ("virustotal", "virus_total", "vt_", "quark", "detection", "detections",
              "positives", "consensus", "validated", "verdict", "malicious_count", "malware_score", "risk_score")

metadata = {"id", "hash", "md5", "sha1", "sha256", "package", "filename", "file_name",
            "name", "date", "timestamp", "year", "month", "category", "family", "source"}

#find the correct input file for each audit, if not specified.
def find_file(path):
    if path.is_file():
        return path
    if not path.exists():
        matches = sorted(p for p in path.parent.glob(path.name + "*")
                         if p.is_file() and p.suffix.lower() in (".csv", ".txt", ""))
    else:
        matches = sorted(p for p in path.rglob("*.csv") if "audit" not in p.name.lower())
    if len(matches) != 1:
        raise ValueError(f"Expected one input for {path}, found: {matches[:30]}")
    return matches[0]


def find_column(columns, options):
    lookup = {c.strip().lower(): c for c in columns}
    return next((lookup[c] for c in options if c in lookup), None)


def audit(path, name):
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate column names")
    label = find_column(columns, label_candidates)
    sample_id = find_column(columns, id_candidates)
    excluded = [c for c in columns if c in (label, sample_id)
                or c.lower().strip().startswith("unnamed:")
                or c.lower().strip() in metadata
                or any(word in c.lower() for word in leak_terms)]
    candidates = [c for c in columns if c not in excluded]
    non_numeric = set()
    missing = Counter()

    labels = Counter()
    total = 0

    # Decide which features are numeric over the entire file, not just one chunk.
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        total += len(chunk)
        missing.update(chunk.isna().sum().to_dict())
        non_numeric.update(c for c in candidates if not pd.api.types.is_numeric_dtype(chunk[c]))
        if label is not None:
            labels.update(chunk[label].fillna("<MISSING>").astype(str).value_counts().to_dict())
    features = [c for c in candidates if c not in non_numeric]

    feature_counts = Counter()
    row_hashes = set()
    feature_labels = {}
    conflicts = set()
    ids = set()
    id_labels = {}
    id_conflicts = set()
    full_duplicates = feature_duplicates = repeated_ids = infinite = 0

    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        if features:

            values = chunk[features].apply(pd.to_numeric, errors="coerce")
            infinite += int(np.isinf(values.to_numpy(dtype=np.float64)).sum())
            hashes = pd.util.hash_pandas_object(values, index=False).to_numpy()
        else:
            hashes = [None] * len(chunk)

        for h in hashes:
            if h is not None:
                feature_duplicates += feature_counts[int(h)] > 0
                feature_counts[int(h)] += 1
        for h in pd.util.hash_pandas_object(chunk, index=False).to_numpy():
            full_duplicates += int(h) in row_hashes
            row_hashes.add(int(h))
        if label is not None and features:
            for h, y in zip(hashes, chunk[label].fillna("<MISSING>").astype(str)):
                h = int(h)
                if h in feature_labels and feature_labels[h] != y:
                    conflicts.add(h)
                else:
                    feature_labels.setdefault(h, y)
        if sample_id is not None:
            values = chunk[sample_id].fillna("<MISSING>").astype(str)

            ys = chunk[label].fillna("<MISSING>").astype(str) if label else [None] * len(chunk)
            for key, y in zip(values, ys):
                repeated_ids += key in ids
                ids.add(key)
                if label is not None:
                    if key in id_labels and id_labels[key] != y:
                        print(f"Conflict found for ID {key}: {id_labels[key]} vs {y}")
                        id_conflicts.add(key)
                    else:
                        id_labels.setdefault(key, y)

#Print the audit summary for this file.
    print(f"\n{name}: {path.name}")
    print("Rows:", total, "Columns:", len(columns), "Numeric features:", len(features))
    print("Label:", label, "ID:", sample_id)
    print("Labels:", dict(labels))

    print("Excluded columns:", excluded)

    print("Non-numeric candidates:", sorted(non_numeric))
    print("Missing cells:", sum(missing.values()), "Missing feature cells:", sum(missing[c] for c in features))
    print("Infinite numeric feature values:", infinite)
    print("Exact duplicates:", full_duplicates, "Feature duplicates:", feature_duplicates)
    print("Repeated feature groups:", sum(v > 1 for v in feature_counts.values()))

    print("Largest feature group:", max(feature_counts.values(), default=0))
    print("Feature groups with conflicting labels:", len(conflicts))

    print("Repeated IDs:", repeated_ids, "IDs with conflicting labels:", len(id_conflicts))

    result = {"tag": name, "path": str(path), "rows": total, "label": label,
              "identifier": sample_id, "features": len(features),
              "missing_feature_cells": sum(missing[c] for c in features),
              "exact_duplicates": full_duplicates, "feature_duplicates": feature_duplicates,
              "feature_conflict_groups": len(conflicts) if label else None,
              "id_duplicates": repeated_ids if sample_id else None,
              "id_conflict_groups": len(id_conflicts) if label and sample_id else None}
    return result, ids


extensive_file = find_file(extensive_path)
validated_file = find_file(validated_path)

if extensive_file.resolve() == validated_file.resolve():
    raise ValueError("Both inputs resolve to the same file")

extensive, extensive_ids = audit(extensive_file, "extensive")
validated, validated_ids = audit(validated_file, "validated_k5")
# Compare IDs between the two files, if both have an ID column.
if extensive["identifier"] and validated["identifier"]:
    overlap = extensive_ids & validated_ids
    print("\nShared sample IDs:", len(overlap))
    if validated_ids:
        print("Validated IDs also in extensive:", f"{len(overlap) / len(validated_ids):.2%}")
else:
    print("\nCannot compare IDs: at least one input has no ID column")
print("Feature-overlap comparisons require identical feature columns in both files.")

# Final summary
summary = pd.DataFrame([extensive, validated])
output = folder / "virus_total_quark_audit_summary.csv"
summary.to_csv(output, index=False)

print("\n", summary.to_string(index=False))

print("Saved:", output)
