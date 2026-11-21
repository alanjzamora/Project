#Project 10: original-label XGBoost baseline, one dataset at a time.


#libraries
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, confusion_matrix

from xgboost import XGBClassifier

from dataLoader import DATASETS, PROJECT_ROOT, read_partition, read_lamda_sparse_partition, verify_manifest

SEED = 4371
TARGET_FPR = 0.05
PARAMS = dict( n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    objective="binary:logistic", eval_metric="logloss",
    tree_method="hist", n_jobs=4, random_state=SEED,
)

#this function finds the threshold that maximizes recall while keeping FPR below the target. It is used to select a threshold on the validation set, which is then applied to the test set.
def threshold_from_validation(y, scores, max_fpr=TARGET_FPR):
    fpr, tpr, thresholds = roc_curve(y, scores)
    valid = np.flatnonzero((fpr <= max_fpr) & np.isfinite(thresholds))

    if len(valid) == 0:
        # Threshold greater than every score produces zero alerts, zero FPR.
        return float(np.nextafter(np.max(scores), np.inf))
    max_recall = np.max(tpr[valid])
    tied = valid[np.isclose(tpr[valid], max_recall, rtol=0, atol=1e-12)]
    # Lowest permissible threshold among maximum-recall thresholds.
    return float(np.min(thresholds[tied]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="EMBER2024")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--allow-large-lamda", action="store_true",
                        help="Legacy option: force dense LAMDA matrices (high RAM usage). Default is sparse.")
    parser.add_argument("--lamda-batch-size", type=int, default=1024,
                        help="Rows per LAMDA Parquet batch (default: 1024)")
    args = parser.parse_args()
    root = args.project_root
    name = args.dataset
    if name == "LAMDA":
        mode = "dense" if args.allow_large_lamda else "sparse numeric CSR"
        print(f"LAMDA loading mode: {mode}", flush=True)

    print(f"Dataset: {name} | value=baseline | column={name}-XGBoost")

    matrices = {}

    for split in ("train", "validation", "test"):
        if name == "LAMDA" and not args.allow_large_lamda:
            X, y, ids = read_lamda_sparse_partition(root, split, args.lamda_batch_size)
        else:
            X, y, ids = read_partition(root, name, split)
        verify_manifest(root, name, split, y, ids)
        matrices[split] = (X, y, ids)
        print(f"{split}: {X.shape}, malware={int(y.sum()):,}", flush=True)
    feature_counts = [matrices[s][0].shape[1] for s in matrices]
    if len(set(feature_counts)) != 1:
        raise ValueError(f"Different feature counts across partitions: {feature_counts}")
    # Exact feature schemas are fixed by the dataset's splitting/extraction scripts.
    for split in matrices:
        if np.unique(matrices[split][1]).size != 2:
            raise ValueError(f"Both classes must be present in {split}")

    trainX, trainY, _ = matrices["train"]
    valX, valY, _ = matrices["validation"]
    testX, testY, testIds = matrices["test"]
    clf = XGBClassifier(**PARAMS)
    start = time.perf_counter()
    clf.fit(trainX, trainY)

    elapsed = time.perf_counter() - start
    val_scores = clf.predict_proba(valX)[:, 1]
    threshold = threshold_from_validation(valY, val_scores)
    val_preds = (val_scores >= threshold).astype(int)
    val_fpr = float(val_preds[valY == 0].mean())
    val_recall = float(val_preds[valY == 1].mean())

    if val_fpr > TARGET_FPR + 1e-10:
        raise AssertionError("Validation FPR exceeds target")

    test_scores = clf.predict_proba(testX)[:, 1]
    test_preds = (test_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(testY, test_preds, labels=[0, 1]).ravel()
    auroc = roc_auc_score(testY, test_scores)
    ap = average_precision_score(testY, test_scores)
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)
    precision = tp / (tp + fp) if tp + fp else float("nan")

    print(f"\nTraining seconds: {elapsed:.2f}")

    print(f"Validation threshold (FPR <= {TARGET_FPR:.0%}): {threshold:.10g}")
    print(f"Validation FPR={val_fpr:.5f}, recall={val_recall:.5f}")

    print(f"TEST: AUROC={auroc:.5f}, AP={ap:.5f}, precision={precision:.5f}, " f"recall={recall:.5f}, FPR={fpr:.5f}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    column = f"{name}-XGBoost"

    new_scores = pd.DataFrame({
        "row_id": testIds.astype(str), "value": "baseline", "column": column,
        "label": testY.astype(int), "score": test_scores.astype(float),
        "threshold": np.repeat(threshold, len(testY)),
    })

    out_path = root / "scores.csv"

    if out_path.exists():
        old = pd.read_csv(out_path, dtype={"row_id": str, "value": str, "column": str})
        expected_cols = list(new_scores.columns)
        if not set(expected_cols).issubset(old.columns):
            raise ValueError(f"Existing scores.csv has unexpected columns: {list(old)}")
        old = old[expected_cols]
        old = old.loc[~((old["value"] == "baseline") & (old["column"] == column))]
        merged = pd.concat([old, new_scores], ignore_index=True)
    else:
        merged = new_scores
    if merged.duplicated(["row_id", "value", "column"]).any():
        raise ValueError("Repeated (row_id, value, column) in scores.csv")
    # Atomic replacement avoids a truncated output if interrupted while writing.
    temp_path = out_path.with_name("scores.csv.tmp")
    merged.to_csv(temp_path, index=False)

    temp_path.replace(out_path)

    metrics_dir = root / "results"
    metrics_dir.mkdir(exist_ok=True)

    metrics = {
        "dataset": name, "value": "baseline", "column": column,
        "train_rows": len(trainY), "validation_rows": len(valY), "test_rows": len(testY),
        "num_features": trainX.shape[1], "training_seconds": elapsed,
        "lamda_encoding": "CSR numeric nonzeros stored; zeros absent (XGBoost missing branch)" if name == "LAMDA" and not args.allow_large_lamda else "dense",
        "threshold": threshold, "target_validation_fpr": TARGET_FPR,
        "validation_fpr": val_fpr, "validation_recall": val_recall,
        "test_auroc": float(auroc), "test_ap": float(ap),
        "test_precision": float(precision), "test_recall": float(recall),
        "test_fpr": float(fpr), "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp), "params": PARAMS,
    }
    (metrics_dir / f"{name}_XGBoost_baseline.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nUpdated {out_path} ({len(new_scores):,} test rows for this column)")
    print("split.csv unchanged; errors.csv not yet generated")

    print(f"To check scores now: python check_final_checkpoint.py --split split.csv "
          "--scores scores.csv --metric auroc --reference baseline --direction higher")
    print("The full submission checker also needs a real errors.csv and at least one other value.")


if __name__ == "__main__":
    main()
