"""EMBER2024 PDF temporal partitions for COSC 4371 Project 10.

Preserves the original JSONL feature representations, generates stable global
row IDs, a checkpoint-compatible split.csv, and reproducibility manifests.
Does NOT train a model or generate scores.csv/errors.csv.
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project\EMBER 2024\data")
OUTPUT_DIR = DATA_DIR.parent / "splits"
DATASET_NAME = "EMBER2024"

WEEK_RANGES = {
    "train": (0, 41),
    "validation": (42, 51),
    "test": (52, 63),
}


def main():
    print("=" * 72)
    print("EMBER2024 PDF: chronological checkpoint-compatible partitions")
    print("=" * 72)

    # Sort inputs so that duplicate resolution is reproducible.
    files = sorted(
        (p for p in DATA_DIR.rglob("*.jsonl")
         if "challenge" not in p.name.lower()),
        key=lambda p: str(p.relative_to(DATA_DIR)).lower(),
    )
    if not files:
        raise FileNotFoundError(f"No source .jsonl files in {DATA_DIR}")

    parts = []
    for path in files:
        part = pd.read_json(path, lines=True)
        if "file_type" in part.columns:
            part = part.loc[part["file_type"].astype(str).str.upper() == "PDF"].copy()
        if part.empty:
            continue
        required = {"sha256", "week_id", "label"}
        missing = required.difference(part.columns)
        if missing:
            raise ValueError(f"{path.name} lacks columns: {sorted(missing)}")
        part["source_file"] = str(path.relative_to(DATA_DIR))
        parts.append(part)
        print(f"Read {path.name}: {len(part):,} PDF rows")

    if not parts:
        raise ValueError("No PDF records found")

    df = pd.concat(parts, ignore_index=True)
    print(f"\nRows before duplicate removal: {len(df):,}")

    if df["sha256"].isna().any() or df["sha256"].astype(str).str.strip().eq("").any():
        raise ValueError("Blank SHA-256 values found; cannot assign stable row IDs")
    df["sha256"] = df["sha256"].astype(str).str.strip().str.lower()

    # A repeated SHA-256 must not have contradictory labels.
    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Labels must all be binary 0/1")
    df["label"] = labels.astype("int8")
    contradictory = int(df.groupby("sha256")["label"].nunique().gt(1).sum())
    if contradictory:
        raise ValueError(f"{contradictory} repeated hashes have conflicting labels")

    week = pd.to_numeric(df["week_id"], errors="coerce")
    if week.isna().any() or (week % 1 != 0).any():
        raise ValueError("Missing or noninteger week_id found")
    df["week_id"] = week.astype(int)

    duplicated_hashes_with_different_week = int(
        df.groupby("sha256")["week_id"].nunique().gt(1).sum()
    )
    if duplicated_hashes_with_different_week:
        print(f"WARNING: {duplicated_hashes_with_different_week:,} hashes appear in multiple weeks")
        print("Retaining the earliest-week record per SHA to avoid later-period leakage")
        # Stable ordering prioritizes earlier week, then source file, then input row.
        df = df.sort_values(["week_id", "source_file"], kind="mergesort")

    before = len(df)
    df = df.drop_duplicates(subset=["sha256"], keep="first").copy()
    removed = before - len(df)
    print(f"Duplicate SHA-256 rows removed: {removed:,}")
    print(f"Rows after duplicate removal: {len(df):,}")

    df["split"] = "excluded"
    for name, (start, end) in WEEK_RANGES.items():
        df.loc[df["week_id"].between(start, end), "split"] = name

    excluded = df.loc[df["split"] == "excluded"]
    if not excluded.empty:
        raise ValueError(
            f"{len(excluded):,} records have week IDs outside 0–63; "
            f"inspect them before creating the final checkpoint files"
        )

    df["row_id"] = "ember2024_" + df["sha256"]
    if df["row_id"].duplicated().any():
        raise AssertionError("Duplicate row IDs found")

    print("\nLEAKAGE CHECK")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        left = df[df["split"] == a]
        right = df[df["split"] == b]
        sha_overlap = len(set(left["sha256"]) & set(right["sha256"]))
        id_overlap = len(set(left["row_id"]) & set(right["row_id"]))
        print(f"{a} vs {b}: shared SHA-256={sha_overlap}, shared row IDs={id_overlap}")
        assert sha_overlap == 0 and id_overlap == 0

    summary_rows = []
    for name in WEEK_RANGES:
        sub = df.loc[df["split"] == name]
        benign = int((sub["label"] == 0).sum())
        malware = int((sub["label"] == 1).sum())
        first, last = WEEK_RANGES[name]
        assert sub["week_id"].between(first, last).all()
        summary_rows.append({
            "dataset": DATASET_NAME, "split": name,
            "rows": len(sub), "percentage": round(100 * len(sub) / len(df), 2),
            "benign": benign, "malware": malware,
            "malware_percentage": round(100 * malware / len(sub), 2),
            "week_start": first, "week_end": last,
        })

    summary = pd.DataFrame(summary_rows)
    print("\nFINAL SPLIT COUNTS")
    print(summary.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df[["row_id", "split", "label"]].assign(dataset=DATASET_NAME)[
        ["row_id", "dataset", "split", "label"]
    ].to_csv(OUTPUT_DIR / "split.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "split_summary.csv", index=False)
    df[["row_id", "sha256", "week_id", "source_file", "split", "label"]].to_csv(
        OUTPUT_DIR / "split_manifest.csv", index=False
    )

    # Keep nested JSON structures intact. Model-specific feature engineering
    # must be fitted on training observations only in the later baseline stage.
    for name in WEEK_RANGES:
        out = OUTPUT_DIR / f"{name}.jsonl.gz"
        sub = df.loc[df["split"] == name].drop(columns=["split", "source_file"])
        sub.to_json(out, orient="records", lines=True, compression="gzip")
        print(f"Saved {out.name}: {len(sub):,} rows")

    print("\nSaved split.csv, split_summary.csv, split_manifest.csv")
    print("Original JSONL files unchanged; labels unchanged.")
    print("No synthetic noise or model scores generated.")
    print("NOTE: SHA-256 overlap checked; feature-identical vectors are not audited here.")


if __name__ == "__main__":
    main()
