#libraries
from pathlib import Path
import numpy as np
import pandas as pd

#Load frozen dataset partitions and check the split manifest.

# Update this if the repo is moved to another machine.
PROJECT_ROOT = Path(r"C:\Users\alan\Desktop\School\Security Analytics\Project")
DATASETS = {
    "EMBER2024": ("EMBER 2024/features", "npz"),
    "Droidware": ("Droidware/splits", "csv"),
    "VirusTotal-Quark-K5": ("virusTotalQuark/splits", "csv"),
}

def read_partition(root: Path, dataset: str, split: str):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset}; choices: {list(DATASETS)}")
    subdir, kind = DATASETS[dataset]
    folder = root / subdir
    # EMBER is stored differently from the two CSV datasets.
    if kind == "npz":
        with np.load(folder / f"{split}.npz", allow_pickle=False) as data:
            for key in ("X", "y", "row_id"):
                if key not in data.files:

                    raise ValueError(f"Missing {key} in {split}.npz")
            X = data["X"].astype(np.float32, copy=False)

            y = data["y"].astype(np.int8, copy=False)

            ids = data["row_id"].astype(str)
    else:
        path = folder / f"{split}.{kind}"
        # Keep IDs as strings so formatting is not lost.
        frame = pd.read_csv(path, dtype={"row_id": str})
        if not {"row_id", "label"}.issubset(frame.columns):
            raise ValueError(f"Missing row_id/label in {path}")
        ids = frame["row_id"].astype(str).to_numpy()
        y = frame["label"].to_numpy(dtype=np.int8)
        columns = [c for c in frame if c not in ("row_id", "label")]
        if not columns or any(not pd.api.types.is_numeric_dtype(frame[c]) for c in columns):
            raise ValueError(f"Non-numeric or empty feature schema: {path}")
        X = frame[columns].to_numpy(dtype=np.float32, copy=True)
        del frame
    # Stop here rather than let a mismatched split reach model training.
    if X.ndim != 2 or len(X) != len(y) or len(y) != len(ids):
        raise ValueError(f"Inconsistent data shapes for {dataset}/{split}")
    if len(set(ids)) != len(ids) or not np.isin(y, [0, 1]).all():

        raise ValueError(f"Invalid IDs or labels in {dataset}/{split}")
    if not np.isfinite(X).all():

        raise ValueError(f"NaN or infinite model features in {dataset}/{split}")
    return X, y, ids

def verify_manifest(root, dataset, split, y, ids):
    manifest_path = root / "split.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing combined manifest: {manifest_path}")

    manifest = pd.read_csv(manifest_path, usecols=["row_id", "dataset", "split", "label"],
                           dtype={"row_id": str, "dataset": str, "split": str})

    subset = manifest.loc[(manifest["dataset"] == dataset) & (manifest["split"] == split)]

    if subset["row_id"].duplicated().any() or len(subset) != len(ids):
        raise ValueError(f"Manifest row count/IDs mismatch for {dataset}/{split}")
    # Compare by row ID; CSV row order is not guaranteed.
    expected = subset.set_index("row_id")["label"]
    if not expected.index.is_unique or set(expected.index) != set(ids):

        raise ValueError(f"Manifest ID set differs from {dataset}/{split}")
    if not np.array_equal(expected.loc[ids].to_numpy(dtype=np.int8), y):

        raise ValueError(f"Manifest labels differ from {dataset}/{split}")
    return True
