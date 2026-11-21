"""EMBER2024 PDF: leakage-conscious numerical feature extraction.

Reads existing chronological partitions in EMBER 2024/splits. Does not
resplit, alter labels, or train a classifier. Learns a fixed numeric schema
from TRAIN ONLY, saves NumPy feature matrices, and checks identical final
model vectors across splits.

Usage:
  python emberFeatureExtract.py

Dependencies: numpy, pandas (no pyarrow required).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project\EMBER 2024")
SPLIT_DIR = ROOT / "splits"
OUTPUT_DIR = ROOT / "features"
SPLITS = ("train", "validation", "test")

# Deliberately conservative: numeric file-structure/content features only.
# These same groups were covered by the preliminary numeric projection audit.
ALLOWED_GROUPS = {
    "byteentropy", "datadirectories", "exports", "general", "header",
    "histogram", "imports", "richheader", "section", "strings",
}

# Drop identifiers, timestamps, target, family and verdict-derived fields.
# Applied to nested paths as an additional safeguard.
BLOCKED_TOKENS = {
    "label", "verdict", "detection", "detect", "ratio", "confidence",
    "family", "avclass", "virustotal", "malicious", "malware",
    "sha256", "sha1", "md5", "tlsh", "hash", "timestamp", "week_id",
    "first_submission_date", "last_analysis_date", "source_file", "row_id",
}

# Only fixed-position NUMERIC arrays are unfolded. Lists of objects/strings
# are intentionally skipped instead of creating row-specific feature names.

MAX_NUMERIC_ARRAY_LENGTH = 512
MAX_RECURSION_DEPTH = 6
MAX_FEATURES = 10000


def iter_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path.name}:{line_number}") from exc


def blocked(path):
    # Match delimited components instead of substring matching: e.g. a
    # legitimate numeric field 'size_ratio' is intentionally excluded.
    lower = path.lower()
    return any(token in lower for token in BLOCKED_TOKENS)


def flatten_numeric(value, path, output, depth=0):
    if depth > MAX_RECURSION_DEPTH or blocked(path):
        return
    if isinstance(value, dict):
        for key, child in value.items():
            flatten_numeric(child, f"{path}.{key}", output, depth + 1)
    elif isinstance(value, (list, tuple)):
        # Exclude variable-length lists of strings/dicts, e.g. imported API
        # names and section objects. They need a separate designed encoder.
        if len(value) > MAX_NUMERIC_ARRAY_LENGTH:
            return
        if all(
            item is None or (
                isinstance(item, (int, float)) and not isinstance(item, bool)
            )
            for item in value
        ):
            for index, item in enumerate(value):
                if item is not None:
                    flatten_numeric(item, f"{path}[{index}]", output, depth + 1)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric_value = float(value)
        if math.isfinite(numeric_value):
            output[path] = numeric_value


def extract(record):
    values = {}
    for group in sorted(ALLOWED_GROUPS):
        if group in record:
            flatten_numeric(record[group], group, values)
    return values


def load_manifest():
    manifest = pd.read_csv(
        SPLIT_DIR / "split.csv",
        dtype={"row_id": str, "dataset": str, "split": str},
    )
    expected = {"row_id", "dataset", "split", "label"}
    if not expected.issubset(manifest.columns):
        raise ValueError(f"Missing manifest columns: {sorted(expected - set(manifest.columns))}")
    if manifest.row_id.isna().any() or manifest.row_id.duplicated().any():
        raise ValueError("Blank or repeated row_id in split.csv")
    if set(manifest.dataset) != {"EMBER2024"} or set(manifest.split) != set(SPLITS):
        raise ValueError("Unexpected dataset/split in EMBER split.csv")
    if not manifest.label.isin([0, 1]).all():
        raise ValueError("Nonbinary labels in split.csv")
    return manifest.set_index("row_id")


def main():
    print("=" * 72)
    print("EMBER2024: MODEL-READY NUMERIC FEATURES + FINAL VECTOR OVERLAP AUDIT")
    print("=" * 72)
    for name in SPLITS:
        if not (SPLIT_DIR / f"{name}.jsonl.gz").exists():
            raise FileNotFoundError(f"Missing {name}.jsonl.gz; run emberSplit.py first")
    manifest = load_manifest()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Discovering numerical columns from TRAIN ONLY...")
    feature_names = set()
    for rec in iter_records(SPLIT_DIR / "train.jsonl.gz"):
        feature_names.update(extract(rec))
        if len(feature_names) > MAX_FEATURES:
            raise ValueError("Feature count exceeded limit; refine ALLOWED_GROUPS")
    columns = sorted(feature_names)
    if not columns:
        raise ValueError("No numerical features extracted; check input record schema")
    pd.DataFrame({"feature": columns}).to_csv(OUTPUT_DIR / "feature_columns.csv", index=False)
    print(f"Training-discovered model features: {len(columns):,}")
    print("First 12 feature names:", columns[:12])
    col_index = {name: i for i, name in enumerate(columns)}

    seen_vectors = {}  # signature -> (split, row_id)
    overlap = Counter()
    ignored_unseen = Counter()
    metrics = []

    for split in SPLITS:
        expected = manifest.loc[manifest.split == split]
        n = len(expected)
        X = np.zeros((n, len(columns)), dtype=np.float32)
        y = np.empty(n, dtype=np.int8)
        ids = []
        filled = 0
        for rec in iter_records(SPLIT_DIR / f"{split}.jsonl.gz"):
            if filled >= n:
                raise ValueError(f"{split}: more rows than split.csv")
            rid = str(rec.get("row_id", "")).strip()
            if not rid or rid not in expected.index:
                raise ValueError(f"{split}: missing/unexpected row_id {rid}")
            label = int(rec["label"])
            if label != int(expected.at[rid, "label"]):
                raise ValueError(f"{split}: label mismatch for {rid}")
            flat = extract(rec)
            for key, value in flat.items():
                idx = col_index.get(key)
                if idx is None:
                    ignored_unseen[split] += 1
                else:
                    as32 = np.float32(value)
                    if not np.isfinite(as32):
                        raise ValueError(f"Float32 overflow: {key}, {rid}")
                    X[filled, idx] = as32
            y[filled] = label
            ids.append(rid)
            filled += 1
        if filled != n or len(set(ids)) != n:
            raise ValueError(f"{split}: expected {n:,}, got {filled:,} or repeated IDs")
        if set(ids) != set(expected.index):
            raise ValueError(f"{split}: manifest rows do not exactly match extracted rows")

        # Signature calculated from the EXACT float32 representation saved to disk.
        local_repeats = 0
        for i, row in enumerate(X):
            signature = hashlib.sha256(row.tobytes()).hexdigest()
            if signature in seen_vectors:
                prior_split, prior_id = seen_vectors[signature]
                if split == prior_split:
                    local_repeats += 1
                else:
                    overlap[(prior_split, split)] += 1
            else:
                seen_vectors[signature] = (split, ids[i])

        # Save exactly the vector used for the overlap test. No fitting on
        # validation/test; absent numeric fields are consistently zero-filled.
        target = OUTPUT_DIR / f"{split}.npz"
        np.savez_compressed(
            target, X=X, y=y, row_id=np.asarray(ids, dtype="U80")
        )
        print(f"{split}: {n:,} rows x {len(columns):,} features; "
              f"within-split repeated vectors={local_repeats:,}; saved {target.name}")
        metrics.append({
            "split": split,
            "rows": n,
            "benign": int((y == 0).sum()),
            "malware": int((y == 1).sum()),
            "features": len(columns),
            "within_split_repeated_vectors": local_repeats,
        })

    print("\nFINAL EXTRACTED-VECTOR OVERLAP CHECK")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        count = overlap[(left, right)]
        print(f"{left} vs {right}: identical model vectors={count:,}")
    print(f"Total unique final model vectors: {len(seen_vectors):,}")
    print("Validation/test numeric fields absent from training schema (ignored occurrences):",
          dict(ignored_unseen))
    pd.DataFrame(metrics).to_csv(OUTPUT_DIR / "extraction_summary.csv", index=False)
    pd.DataFrame([
        {"left": left, "right": right, "identical_model_vectors": overlap[(left, right)]}
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ]).to_csv(OUTPUT_DIR / "model_vector_overlap.csv", index=False)
    print(f"\nSaved extracted features and reports to: {OUTPUT_DIR}")
    print("No split, source data, or labels modified. No model trained.")
    if sum(overlap.values()):
        print("WARNING: Extracted model vectors overlap across temporal partitions. "
              "Review before reporting leakage-safe evaluation.")
    else:
        print("PASS: No exact float32 model vectors cross temporal partitions.")
    print("LIMITATION: Variable-length lists of objects/strings and non-numeric "
          "features are intentionally excluded; document this feature selection.")


if __name__ == "__main__":
    main()
