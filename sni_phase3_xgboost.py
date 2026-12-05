r"""Run Phase 3 XGBoost against saved Phase 1 assignments and Phase 2 masks.

Run from the Project root:
    .\AQuA\.venv\Scripts\python.exe .\sni_phase3_xgboost.py --dataset Droidware
    .\AQuA\.venv\Scripts\python.exe .\sni_phase3_xgboost.py --dataset EMBER2024
    .\AQuA\.venv\Scripts\python.exe .\sni_phase3_xgboost.py --dataset VirusTotal-Quark-K5

Results are intentionally separate from the previously validated Phase 3 config.
No existing results are overwritten. No phase 1 or phase 2 computations are rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

PROJECT = Path(__file__).resolve().parent
SNI = PROJECT / 'SyntheticNoiseIllusion'
GENERAL = PROJECT / 'General'
for folder in (SNI, GENERAL):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from dataLoader import read_partition, verify_manifest
from sni_phase2_clean_controls import source_fingerprint, sha_array, read_assignment
from sni_phase3_train import read_saved_masks, atomic_json, atomic_npz

DATASETS = ('VirusTotal-Quark-K5', 'EMBER2024', 'Droidware')
MECHANISMS = ('random', 'boundary', 'subgroup')
METHODS = ('uncleaned', 'aqua_filtered', 'random_removed')
MODEL = 'XGBoost'


def parser_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--mechanisms', nargs='+', choices=MECHANISMS, default=list(MECHANISMS))
    p.add_argument('--rate', type=float, choices=(0.05,), default=0.05)
    p.add_argument('--seed', type=int, default=4371)
    p.add_argument('--phase1-root', type=Path, default=SNI / 'results' / 'phase1')
    p.add_argument('--phase2-root', type=Path, default=SNI / 'results' / 'phase2')
    p.add_argument('--output-root', type=Path, default=SNI / 'results' / 'phase3_xgboost')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.repeats <= 3 or a.threads < 1:
        p.error('repeats must be 1..3 and threads must be positive')
    return a


def xgb_parameters(seed, threads):
    return dict(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        objective='binary:logistic', eval_metric='logloss',
        tree_method='hist', n_jobs=threads, random_state=seed,
    )


def load_splits(dataset):
    parts = {}
    for split in ('train', 'validation', 'test'):
        x, y, ids = read_partition(PROJECT, dataset, split)
        verify_manifest(PROJECT, dataset, split, y, ids)
        parts[split] = (x, y, ids)
        print(f'{dataset} {split}: {x.shape}, positives={int(np.sum(y)):,}', flush=True)
    sizes = [parts[k][0].shape[1] for k in parts]
    if len(set(sizes)) != 1:
        raise ValueError(f'Feature counts differ across partitions: {sizes}')
    return parts


def run_condition(args, parts, config_id, repeat, mechanism):
    x_train, true_y, train_ids = parts['train']
    x_test, test_y, test_ids = parts['test']
    seed = args.seed + repeat - 1
    stem = f'repeat{repeat}_{mechanism}'
    p1dir = args.phase1_root / args.dataset / f'rate{args.rate:.3f}'
    p2dir = args.phase2_root / args.dataset / f'rate{args.rate:.3f}'
    p1file = p1dir / f'{stem}.npz'
    p1json = p1dir / f'{stem}.json'
    p2file = p2dir / f'{stem}.npz'
    p2json = p2dir / f'{stem}.json'
    for path in (p1file, p1json, p2file, p2json):
        if not path.is_file():
            raise FileNotFoundError(f'Missing prerequisite: {path}')

    fingerprint = source_fingerprint(train_ids, true_y)
    expected = dict(dataset=args.dataset, repeat=repeat, mechanism=mechanism,
                    seed=seed, noise_rate=args.rate, source_fingerprint=fingerprint)
    for path in (p1json, p2json):
        meta = json.loads(path.read_text(encoding='utf8'))
        for k, v in expected.items():
            if meta.get(k) != v:
                raise ValueError(f'{path}: Phase metadata mismatch for {k}')

    noisy, injected = read_assignment(
        p1file, train_ids, true_y, fingerprint, round(len(true_y) * args.rate))
    aqua, random_flags, mask_metadata = read_saved_masks(
        p2file, p2json, noisy, injected, train_ids)
    masks = {'uncleaned': np.zeros(len(noisy), dtype=bool),
             'aqua_filtered': aqua, 'random_removed': random_flags}
    out_dir = args.output_root / config_id / args.dataset / f'rate{args.rate:.3f}' / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n{args.dataset}: {stem}, seed={seed}, flagged={int(aqua.sum()):,}', flush=True)
    records = []

    for method in METHODS:
        out_json = out_dir / f'{MODEL}_{method}.json'
        out_npz = out_dir / f'{MODEL}_{method}_predictions.npz'
        identity = dict(
            config_id=config_id, dataset=args.dataset, repeat=repeat, seed=seed,
            mechanism=mechanism, method=method, model=MODEL,
            noisy_y_sha256=sha_array(noisy.astype(np.uint8)),
            aqua_mask_sha256=mask_metadata['aqua_mask_sha256'],
            random_mask_sha256=mask_metadata['random_mask_sha256'],
            test_ids_sha256=sha_array(np.asarray(test_ids.astype(str), dtype='U')),
        )
        if out_json.exists() or out_npz.exists():
            if not (out_json.exists() and out_npz.exists()):
                raise RuntimeError(f'Partial existing result, refusing overwrite: {out_json}')
            saved = json.loads(out_json.read_text(encoding='utf8'))
            if any(saved.get(k) != v for k, v in identity.items()):
                raise ValueError(f'Existing result identity mismatch: {out_json}')
            with np.load(out_npz, allow_pickle=False) as z:
                if not (np.array_equal(z['row_id'].astype(str), test_ids.astype(str))
                        and np.array_equal(z['label'], test_y)):
                    raise ValueError(f'Existing test rows/labels mismatch: {out_npz}')
                scores = z['score']
            if not np.isclose(roc_auc_score(test_y, scores), saved['test_auroc'], atol=1e-10):
                raise ValueError(f'Existing AUROC mismatch: {out_json}')
            if not np.isclose(average_precision_score(test_y, scores), saved['test_ap'], atol=1e-10):
                raise ValueError(f'Existing AP mismatch: {out_json}')
            print(f'  SKIP verified: {MODEL}/{method}', flush=True)
            records.append(saved)
            continue

        keep = ~masks[method]
        if np.unique(noisy[keep]).size != 2:
            raise ValueError(f'{stem}/{method}: filtered training set has fewer than two classes')
        params = xgb_parameters(seed, args.threads)
        model = XGBClassifier(**params)
        started = time.perf_counter()
        model.fit(x_train[keep], noisy[keep])
        scores = np.asarray(model.predict_proba(x_test)[:, 1], dtype=np.float64)
        if scores.shape != (len(test_y),) or not np.isfinite(scores).all():
            raise ValueError(f'{stem}/{method}: nonfinite or wrong-shaped test predictions')
        auroc = float(roc_auc_score(test_y, scores))
        ap = float(average_precision_score(test_y, scores))
        details = dict(train_rows=int(keep.sum()), seconds=round(time.perf_counter()-started, 3),
                       xgb_parameters=params, feature_count=int(x_train.shape[1]))
        saved = {**identity, 'noise_rate': args.rate, 'train_rows': int(keep.sum()),
                 'removed_rows': int((~keep).sum()), 'test_rows': int(len(test_y)),
                 'test_positive': int(test_y.sum()), 'test_auroc': auroc, 'test_ap': ap,
                 'threshold': 0.5, 'details': details,
                 'phase1_assignment': str(p1file.resolve()),
                 'phase2_controls': str(p2file.resolve())}
        # Atomic writes; a crash between files is detected on the next invocation.
        atomic_npz(out_npz, row_id=np.asarray(test_ids, dtype=str),
                   label=test_y.astype(np.int8), score=scores)
        atomic_json(out_json, saved)
        records.append(saved)
        print(f'  SAVED: {MODEL}/{method} AUROC={auroc:.5f} AP={ap:.5f}', flush=True)
    return records


def main():
    args = parser_args()
    config = dict(
        model=MODEL, training_methods=list(METHODS), rate=args.rate,
        seed_rule=f'{args.seed}+repeat-1', xgb=xgb_parameters(args.seed, args.threads),
        preprocess='original frozen numeric features; no additional scaling or feature selection',
        label_cleaner='official AQuA Phase 2 saved flags (never recomputed)',
    )
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode('utf8')).hexdigest()[:12]
    print(f'XGBoost configuration: {config_id}; output root: {args.output_root / config_id}', flush=True)
    parts = load_splits(args.dataset)
    records = []
    for repeat in range(1, args.repeats + 1):
        for mechanism in args.mechanisms:
            records.extend(run_condition(args, parts, config_id, repeat, mechanism))
    directory = args.output_root / config_id / args.dataset / f'rate{args.rate:.3f}'
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != 'details'}
                  for r in records]).to_csv(directory / 'model_summary.csv', index=False)
    print(f'\nXGBOOST PHASE 3: {len(records)} results checked; saved under {directory}', flush=True)
    print('No Phase 1 assignments or Phase 2 masks were regenerated.', flush=True)


if __name__ == '__main__':
    main()
