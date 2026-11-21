'Train the two classifiers with the three saved training treatments.'
from __future__ import annotations

import argparse
import hashlib
import json

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
GENERAL = PROJECT / 'General'
for folder in (HERE, GENERAL):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from dataLoader import read_partition, verify_manifest
from sni_phase2_clean_controls import source_fingerprint, sha_array, read_assignment, check_masks

DATASETS = ('VirusTotal-Quark-K5', 'EMBER2024', 'Droidware')
MECHANISMS = ('random', 'boundary', 'subgroup')
METHODS = ('uncleaned', 'aqua_filtered', 'random_removed')
MODELS = ('LogisticRegression', 'TinyFTTransformer')

def atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.tmp')
    part.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')

    os.replace(part, path)

def atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(part, **arrays)
    os.replace(part, path)

def make_lr(x_fit, y_fit, x_test, seed, c, max_iter):
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(
        C=c, max_iter=max_iter, solver='lbfgs', random_state=seed))
    begin = time.perf_counter()

    # Keep convergence warnings in the saved run details.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', ConvergenceWarning)
        pipeline.fit(x_fit, y_fit)
    notices = [str(item.message) for item in w if issubclass(item.category, ConvergenceWarning)]

    pred = pipeline.predict_proba(x_test)[:, 1].astype(np.float64)
    estimator = pipeline[-1]
    return pred, dict(train_rows=int(len(y_fit)), seconds=round(time.perf_counter()-begin, 3),
                      convergence_warning=bool(notices), convergence_notes=notices,
                      n_iter=int(np.max(estimator.n_iter_)))

def prepare_ft_features(x_train, noisy, x_val, x_test, max_features):

    import warnings as _warnings
    from sklearn.feature_selection import SelectKBest, f_classif

    if x_train.shape[1] > max_features:
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore', RuntimeWarning)
            select = SelectKBest(f_classif, k=max_features)
            select.fit(x_train, noisy)
        indices = np.flatnonzero(select.get_support()).astype(int)
    else:
        indices = np.arange(x_train.shape[1], dtype=int)

    scaler = StandardScaler()
    tx = np.clip(scaler.fit_transform(x_train[:, indices]), -5., 5.).astype(np.float32)
    vx = np.clip(scaler.transform(x_val[:, indices]), -5., 5.).astype(np.float32)
    ex = np.clip(scaler.transform(x_test[:, indices]), -5., 5.).astype(np.float32)
    if not all(np.isfinite(arr).all() for arr in (tx, vx, ex)):
        raise ValueError('Nonfinite transformed transformer features')

    return tx, vx, ex, indices

def read_saved_masks(phase2_npz, phase2_json, noisy, injected, ids):

    meta = json.loads(phase2_json.read_text(encoding='utf-8'))
    with np.load(phase2_npz, allow_pickle=False) as z:
        aqua = z['aqua_flags'].astype(bool)
        random_flags = z['random_flags'].astype(bool)
        noisy_hash = str(z['noisy_y_sha256'].item())
        ids_hash = str(z['row_ids_sha256'].item())

    # Saved masks must belong to these exact training labels.
    if noisy_hash != sha_array(noisy.astype(np.uint8)):
        raise ValueError('Phase 2 noisy label fingerprint mismatch')
    if ids_hash != sha_array(np.asarray(ids.astype(str), dtype='U')):
        raise ValueError('Phase 2 train ID fingerprint mismatch')
    if sha_array(aqua.astype(np.uint8)) != meta['aqua_mask_sha256']:
        raise ValueError('Phase 2 AQuA mask hash mismatch')
    if sha_array(random_flags.astype(np.uint8)) != meta['random_mask_sha256']:
        raise ValueError('Phase 2 random mask hash mismatch')

    per_class = check_masks(noisy, injected, aqua, random_flags)
    if per_class != meta['removed_by_observed_class']:
        raise ValueError('Phase 2 class-matched control count mismatch')

    return aqua, random_flags, meta

def train_condition(args, dataset, repeat, mechanism, all_splits, config, config_id):
    x_train, true_y, train_ids, x_val, val_y, val_ids, x_test, test_y, test_ids = all_splits

    seed = args.seed + repeat - 1
    stem = f'repeat{repeat}_{mechanism}'
    p1dir = args.phase1_root / dataset / f'rate{args.rate:.3f}'
    p2dir = args.phase2_root / dataset / f'rate{args.rate:.3f}'
    p1file = p1dir / f'{stem}.npz'
    p2file = p2dir / f'{stem}.npz'
    p2json = p2dir / f'{stem}.json'
    p1json = p1dir / f'{stem}.json'
    for path in (p1file, p2file, p2json, p1json):
        if not path.is_file():
            raise FileNotFoundError(f'Missing prerequisite file: {path}')

    fp = source_fingerprint(train_ids, true_y)
    info = json.loads(p1json.read_text(encoding='utf8'))
    expected = dict(dataset=dataset, repeat=repeat, mechanism=mechanism,
                    seed=seed, noise_rate=args.rate, source_fingerprint=fp)
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f'Phase 1 metadata mismatch for {key}: {p1json}')
    noisy, injected = read_assignment(p1file, train_ids, true_y, fp, round(len(true_y) * args.rate))
    aqua, random_flags, p2meta = read_saved_masks(p2file, p2json, noisy, injected, train_ids)
    for key, value in expected.items():
        if p2meta.get(key) != value:
            raise ValueError(f'Phase 2 metadata mismatch for {key}: {p2json}')

    flags_by_method = {'uncleaned': np.zeros(len(noisy), dtype=bool),
                       'aqua_filtered': aqua, 'random_removed': random_flags}
    out_dir = args.output_root / config_id / dataset / f'rate{args.rate:.3f}' / stem
    print(f'\n=== {dataset}: {stem}; seed={seed}, AQuA removes {aqua.sum():,} ===', flush=True)

    ft_data = None
    outputs = []

    for model in args.models:
        for method in METHODS:
            out_json = out_dir / f'{model}_{method}.json'
            out_npz = out_dir / f'{model}_{method}_predictions.npz'
            identity = dict(config_id=config_id, dataset=dataset, repeat=repeat,
                            seed=seed, mechanism=mechanism, method=method,
                            model=model, noisy_y_sha256=sha_array(noisy.astype(np.uint8)),
                            aqua_mask_sha256=p2meta['aqua_mask_sha256'],
                            random_mask_sha256=p2meta['random_mask_sha256'],
                            test_ids_sha256=sha_array(np.asarray(test_ids.astype(str), dtype='U')))

            # Never mix a half-finished result with a fresh model run.
            if out_json.exists() or out_npz.exists():
                if not (out_json.exists() and out_npz.exists()):
                    raise RuntimeError(f'Partial result (do not overwrite): {out_json}')
                saved = json.loads(out_json.read_text(encoding='utf8'))
                if any(saved.get(k) != v for k, v in identity.items()):
                    raise ValueError(f'Existing result identity mismatch: {out_json}')
                with np.load(out_npz, allow_pickle=False) as z:
                    old_pred = z['score']
                    if not np.array_equal(z['row_id'].astype(str), test_ids.astype(str)) or not np.array_equal(z['label'], test_y):
                        raise ValueError(f'Existing predictions mismatch test split: {out_npz}')
                    if not np.isclose(roc_auc_score(test_y, old_pred), saved['test_auroc'], atol=1e-10):
                        raise ValueError(f'Saved AUROC mismatch predictions: {out_npz}')
                outputs.append(saved)
                print(f'  SKIP verified: {model} / {method}', flush=True)
                continue

            keep = ~flags_by_method[method]
            if len(np.unique(noisy[keep])) != 2:
                raise ValueError('A training condition has fewer than two classes')
            if model == 'LogisticRegression':
                scores, details = make_lr(x_train[keep], noisy[keep], x_test, seed,
                                          args.lr_C, args.lr_max_iter)
            else:
                if ft_data is None:
                    from runTinyFTAqua import train_one
                    ft_data = prepare_ft_features(x_train, noisy, x_val, x_test, args.max_features)
                from runTinyFTAqua import train_one
                tx, vx, ex, indices = ft_data
                result, scores = train_one(tx[keep], noisy[keep], vx, val_y, ex, test_y,
                                           args, seed, f'{dataset} {stem} {method}')
                details = {**result, 'selected_feature_count': int(len(indices)),
                           'feature_indices_sha256': sha_array(indices.astype(np.int32))}

            scores = np.asarray(scores, dtype=np.float64)
            if scores.shape != (len(test_y),) or not np.isfinite(scores).all():
                raise ValueError('Invalid test probabilities')

            auroc = float(roc_auc_score(test_y, scores))
            ap = float(average_precision_score(test_y, scores))
            result_row = {**identity, 'noise_rate': args.rate, 'train_rows': int(keep.sum()),
                          'removed_rows': int((~keep).sum()), 'test_rows': int(len(test_y)),
                          'test_positive': int(test_y.sum()), 'test_auroc': auroc, 'test_ap': ap,
                          'threshold': 0.5, 'details': details,
                          'phase1_assignment': str(p1file.resolve()),
                          'phase2_controls': str(p2file.resolve())}
            atomic_npz(out_npz, row_id=np.asarray(test_ids, dtype=str),
                       label=test_y.astype(np.int8), score=scores)
            atomic_json(out_json, result_row)
            outputs.append(result_row)
            print(f'  SAVED: {model} / {method} AUROC={auroc:.5f} AP={ap:.5f} '
                  f'rows={keep.sum():,}', flush=True)
    return outputs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--rate', type=float, choices=(0.05,), default=0.05)
    parser.add_argument('--seed', type=int, default=4371)
    parser.add_argument('--mechanisms', nargs='+', choices=MECHANISMS, default=list(MECHANISMS))
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--phase1-root', type=Path, default=HERE / 'results' / 'phase1')
    parser.add_argument('--phase2-root', type=Path, default=HERE / 'results' / 'phase2')
    parser.add_argument('--output-root', type=Path, default=HERE / 'results' / 'phase3')
    parser.add_argument('--lr-C', type=float, default=1.0)
    parser.add_argument('--lr-max-iter', type=int, default=2000)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--heads', type=int, default=2)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--max-features', type=int, default=96)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=0.0001)
    parser.add_argument('--min-delta', type=float, default=1e-5)
    parser.add_argument('--threads', type=int, default=4)

    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 3 or args.epochs < 1 or args.patience < 1:
        parser.error('Require repeats 1..3; epochs and patience >= 1')
    if args.width % args.heads != 0 or min(args.width, args.heads, args.layers, args.batch_size, args.threads, args.max_features) < 1:
        parser.error('Invalid architecture / batch / thread settings')
    if args.lr_C <= 0 or args.lr_max_iter < 1:
        parser.error('Invalid logistic-regression settings')
    import torch

    torch.set_num_threads(args.threads)
    config = dict(models=sorted(args.models), training_methods=list(METHODS),
                  rate=args.rate, seed_rule='4371+repeat-1', lr_C=args.lr_C,
                  lr_max_iter=args.lr_max_iter, ft_width=args.width,
                  ft_heads=args.heads, ft_layers=args.layers, ft_max_features=args.max_features,
                  ft_batch_size=args.batch_size, ft_epochs=args.epochs,
                  ft_patience=args.patience, ft_dropout=args.dropout, ft_lr=args.lr,
                  ft_weight_decay=args.weight_decay, ft_min_delta=args.min_delta,
                  preprocess='LR:train-subset scaler; FT:all-noisy-train feature-selection+scaling',
                  label_cleaner='official AQuA Phase 2 saved flags (never recomputed)')

    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode('utf8')).hexdigest()[:12]
    print(f'Configuration: {config_id}; outputs: {args.output_root / config_id}', flush=True)
    x_train, y_train, ids_train = read_partition(PROJECT, args.dataset, 'train')
    x_val, y_val, ids_val = read_partition(PROJECT, args.dataset, 'validation')
    x_test, y_test, ids_test = read_partition(PROJECT, args.dataset, 'test')
    for split, y, ids in [('train', y_train, ids_train), ('validation', y_val, ids_val), ('test', y_test, ids_test)]:
        verify_manifest(PROJECT, args.dataset, split, y, ids)
    all_splits = (x_train, y_train, ids_train, x_val, y_val, ids_val, x_test, y_test, ids_test)

    results = []
    for repeat in range(1, args.repeats + 1):
        for mechanism in args.mechanisms:
            results.extend(train_condition(args, args.dataset, repeat, mechanism,
                                           all_splits, config, config_id))
    directory = args.output_root / config_id / args.dataset / f'rate{args.rate:.3f}'
    summary = directory / 'model_summary.csv'
    flat = [{k: v for k, v in r.items() if k != 'details'} for r in results]
    pd.DataFrame(flat).to_csv(summary, index=False)

    print(f'\nPHASE 3: {len(results)} verified model results; summary: {summary}', flush=True)
    print('No AQuA detection or noise injection was rerun.', flush=True)

if __name__ == '__main__':
    main()
