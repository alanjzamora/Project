"""Audit the finalized EMBER2024 PDF splits for COSC 4371 Project 10.

Reads the EXISTING split outputs. Does not modify them or train models.
Checks: label/week consistency, SHA and row-ID overlap, family overlap,
and duplicate *raw JSON feature payloads* (not the final extracted model vector).
Run after emberSplit.py. Python 3.9+; pandas required.
"""

import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project\EMBER 2024")
SPLIT_DIR = ROOT / "splits"
SPLITS = {"train": (0, 41), "validation": (42, 51), "test": (52, 63)}

# Non-model metadata; these must not enter the raw-feature signature.
# IMPORTANT: Align this list with the baseline's *actual feature extractor*.
EXCLUDED_FROM_FEATURE_SIGNATURE = {
    "row_id", "sha256", "label", "week_id", "first_submission_date",
    "last_analysis_date", "family", "file_type", "source_file", "split",
    "appeared", "timestamp", "date", "avclass", "malware_family",
}


# Preliminary numeric-feature projection ONLY. This is deliberately not
# the final XGBoost feature vector; keep the split script unchanged.
AUDIT_NUMERIC_FIELDS = (
    "general", "header", "section", "strings", "histogram",
    "byteentropy", "datadirectories", "richheader", "imports", "exports",
)
MAX_SEQUENCE_ELEMENTS = 256


def _collect_numeric(value, path, destination):
    if isinstance(value, dict):
        for key, child in value.items():
            _collect_numeric(child, f"{path}/{key}", destination)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value[:MAX_SEQUENCE_ELEMENTS]):
            _collect_numeric(child, f"{path}/{i}", destination)
    elif isinstance(value, (bool, int, float)):
        number = float(value)
        if math.isfinite(number):
            destination[path] = number


def numeric_projection_signature(record):
    """Hash selected numeric leaves; no label, identity, verdict or family fields."""
    projection = {}
    for field in AUDIT_NUMERIC_FIELDS:
        if field in record:
            _collect_numeric(record[field], field, projection)
    canonical = json.dumps(projection, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize(value):
    """Convert JSON-serializable values into canonical nested JSON structures."""
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


def signature(record):
    features = {
        k: normalize(v)
        for k, v in record.items()
        if k not in EXCLUDED_FROM_FEATURE_SIGNATURE
    }
    blob = json.dumps(features, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), tuple(sorted(features.keys()))


def read_rows(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for i, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid JSON at {path.name}:{i}") from exc


def main():
    print("=" * 75)
    print("EMBER2024: POST-SPLIT DATA AND RAW-FEATURE LEAKAGE AUDIT")
    print("=" * 75)

    for name in SPLITS:
        path = SPLIT_DIR / f"{name}.jsonl.gz"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run emberSplit.py first")

    split_csv = SPLIT_DIR / "split.csv"
    manifest_path = SPLIT_DIR / "split_manifest.csv"
    if not split_csv.exists() or not manifest_path.exists():
        raise FileNotFoundError("Missing split.csv or split_manifest.csv")

    manifest = pd.read_csv(split_csv, dtype={"row_id": "string", "dataset": "string", "split": "string"})
    required = {"row_id", "dataset", "split", "label"}
    if not required.issubset(manifest):
        raise ValueError(f"split.csv missing: {sorted(required - set(manifest))}")
    if manifest["row_id"].isna().any() or manifest["row_id"].duplicated().any():
        raise ValueError("split.csv has missing or duplicated row IDs")
    if not set(manifest["split"]).issubset(SPLITS):
        raise ValueError("Unexpected split name in split.csv")
    if not set(manifest["label"]).issubset({0, 1}):
        raise ValueError("Nonbinary label in split.csv")
    manifest_key = manifest.set_index("row_id")[["dataset", "split", "label"]]

    counts = defaultdict(Counter)
    seen_ids = set()
    seen_sha = {}
    seen_features = {}
    feature_overlap = Counter()
    sha_overlap = Counter()
    families = defaultdict(set)
    family_rows = Counter()
    duplicate_features_inside = Counter()
    label_conflict_raw = 0
    feature_labels = {}
    key_schemas = Counter()
    key_examples = {}
    missing_sha = 0
    missing_family = 0
    missing_dates = 0
    time_min = None
    time_max = None
    row_map = []
    all_rows = 0
    numeric_signatures_by_split = defaultdict(Counter)
    numeric_projections = []
    included_numeric_fields = set()

    for name, (min_week, max_week) in SPLITS.items():
        print(f"Reading {name}.jsonl.gz...")
        for record in read_rows(SPLIT_DIR / f"{name}.jsonl.gz"):
            all_rows += 1
            counts[name]["rows"] += 1
            rid = str(record.get("row_id", "")).strip()
            sha = str(record.get("sha256", "")).strip().lower()
            week = record.get("week_id")
            label = record.get("label")
            if not rid or rid == "None" or rid in seen_ids:
                raise ValueError(f"Missing/repeated row_id: {rid}")
            seen_ids.add(rid)
            if rid not in manifest_key.index:
                raise ValueError(f"Row ID {rid} not in split.csv")
            m = manifest_key.loc[rid]
            if m["split"] != name or int(m["label"]) != label or m["dataset"] != "EMBER2024":
                raise ValueError(f"split.csv mismatch for {rid}")
            if label not in (0, 1):
                raise ValueError(f"Invalid binary label for {rid}: {label}")
            if not isinstance(week, (int, float)) or not min_week <= week <= max_week:
                raise ValueError(f"Out-of-range week {week} in {name} for {rid}")
            counts[name]["malware" if label == 1 else "benign"] += 1
            if not sha or sha == "None":
                missing_sha += 1
            elif sha in seen_sha:
                prior = seen_sha[sha]
                if prior != name:
                    sha_overlap["|".join(sorted([prior, name]))] += 1
            else:
                seen_sha[sha] = name

            numeric_sig = numeric_projection_signature(record)
            numeric_signatures_by_split[name][numeric_sig] += 1
            numeric_projections.append((rid, name, numeric_sig))
            included_numeric_fields.update(set(record) & set(AUDIT_NUMERIC_FIELDS))

            sig, keys = signature(record)
            key_schemas[keys] += 1
            if keys not in key_examples:
                key_examples[keys] = name
            if sig in seen_features:
                prior = seen_features[sig]
                if prior != name:
                    feature_overlap["|".join(sorted([prior, name]))] += 1
                else:
                    duplicate_features_inside[name] += 1
            else:
                seen_features[sig] = name
            if sig in feature_labels and feature_labels[sig] != label:
                label_conflict_raw += 1
            else:
                feature_labels[sig] = label

            family = record.get("family")
            if family is None or str(family).strip() == "":
                missing_family += 1
            else:
                families[name].add(str(family))
                family_rows[name] += 1
            ts = record.get("first_submission_date")
            if ts is None:
                missing_dates += 1
            else:
                try:
                    numeric_ts = float(ts)
                    time_min = numeric_ts if time_min is None else min(time_min, numeric_ts)
                    time_max = numeric_ts if time_max is None else max(time_max, numeric_ts)
                except (TypeError, ValueError):
                    missing_dates += 1
            row_map.append((rid, name, label))

    if len(manifest) != all_rows:
        raise ValueError(f"split.csv has {len(manifest):,} rows, but JSONL has {all_rows:,}")
    if len(seen_ids) != len(manifest):
        raise ValueError("Some manifest IDs were not found in JSONL partitions")
    print("\nFINAL SPLIT COUNTS")
    rows = []
    for name in SPLITS:
        c = counts[name]
        rows.append({"dataset": "EMBER2024", "split": name,
                     "rows": c["rows"], "benign": c["benign"], "malware": c["malware"],
                     "malware_pct": round(100 * c["malware"] / c["rows"], 2)})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nTotal retained: {all_rows:,}; missing SHA256: {missing_sha:,}")
    print("First submission dates:",
          pd.to_datetime(time_min, unit="s", utc=True) if time_min is not None else "unavailable",
          "to",
          pd.to_datetime(time_max, unit="s", utc=True) if time_max is not None else "unavailable")
    print(f"Missing first submission dates: {missing_dates:,}")
    print(f"Family metadata: {sum(family_rows.values()):,} rows; missing: {missing_family:,}")
    print(f"Distinct families across dataset: {len(set().union(*families.values())):,}")

    print("\nLEAKAGE CHECK")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        key = "|".join(sorted([a, b]))
        family_overlap = len(families[a] & families[b])
        print(f"{a} vs {b}: shared SHA256 rows={sha_overlap[key]:,}, "
              f"shared RAW feature payload rows={feature_overlap[key]:,}, "
              f"shared family names={family_overlap:,}")
    print(f"Unique raw feature payloads: {len(seen_features):,}")
    print(f"Repeated raw feature payload rows within partitions: {dict(duplicate_features_inside)}")
    print(f"Raw payload rows with label differing from an earlier identical payload: {label_conflict_raw:,}")
    print(f"Distinct feature-key schemas encountered: {len(key_schemas):,}")
    for keys, count in key_schemas.most_common(3):
        print(f"  {count:,} rows; payload keys: {list(keys)}")

    print("\nNUMERIC-PROJECTION OVERLAP CHECK (preliminary)")
    print("Included top-level fields:", sorted(included_numeric_fields))
    if not included_numeric_fields:
        print("WARNING: None of the selected numeric feature fields were found")

    all_projection_counts = Counter()
    for counter in numeric_signatures_by_split.values():
        all_projection_counts.update(counter)
    print(f"Unique numeric projections: {len(all_projection_counts):,}")
    print(f"Repeated numeric-projection rows: "
          f"{all_rows - len(all_projection_counts):,}")

    pair_summary = []
    for a, b in [("train", "validation"), ("train", "test"),
                 ("validation", "test")]:
        shared = (numeric_signatures_by_split[a].keys()
                  & numeric_signatures_by_split[b].keys())
        left_rows = sum(numeric_signatures_by_split[a][sig] for sig in shared)
        right_rows = sum(numeric_signatures_by_split[b][sig] for sig in shared)
        print(f"{a} vs {b}: shared numeric projections={len(shared):,}, "
              f"affected {a} rows={left_rows:,}, affected {b} rows={right_rows:,}")
        pair_summary.append({"split_a": a, "split_b": b,
                             "shared_projection_groups": len(shared),
                             "affected_a_rows": left_rows,
                             "affected_b_rows": right_rows})
    pd.DataFrame(numeric_projections,
                 columns=["row_id", "split", "numeric_projection_sha256"]).to_csv(
                     SPLIT_DIR / "numeric_projection_audit.csv", index=False)
    pd.DataFrame(pair_summary).to_csv(
        SPLIT_DIR / "numeric_projection_overlap_summary.csv", index=False)
    print("Saved numeric_projection_audit.csv and "
          "numeric_projection_overlap_summary.csv")
    print("NOTE: A numeric projection is NOT the model's final extracted vector; "
          "recheck with the actual extractor before claiming zero feature leakage.")

    # A duplicate raw payload means identical canonicalized nested JSON values.
    # The converse does not hold: model feature extraction can collapse distinct
    # JSON objects to the same numeric vector. Repeat this audit on actual model
    # vectors once the baseline feature extractor is finalized.
    print("\nNOTE: Raw-feature overlap is a proxy, not the definitive extracted-vector check.")
    print("No original data, splits, or labels were changed.")

    pd.DataFrame(rows).to_csv(SPLIT_DIR / "ember_audit_split_summary.csv", index=False)
    pd.DataFrame([{
        "dataset": "EMBER2024", "total_rows": all_rows,
        "unique_raw_feature_payloads": len(seen_features),
        "raw_payload_cross_partition_overlap_rows": sum(feature_overlap.values()),
        "sha256_cross_partition_overlap_rows": sum(sha_overlap.values()),
        "missing_sha256": missing_sha, "missing_first_submission_date": missing_dates,
        "unique_family_names": len(set().union(*families.values())),
    }]).to_csv(SPLIT_DIR / "ember_audit_summary.csv", index=False)
    print("Saved audit summaries to", SPLIT_DIR)


if __name__ == "__main__":
    main()
