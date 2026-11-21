'Inject synthetic label noise and evaluate different cleaning approaches.'
# Keep the original splits unchanged. Some checks here are for mismatched reruns.
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from dataLoader import PROJECT_ROOT, read_partition, verify_manifest
from trainXGBoost import PARAMS, TARGET_FPR, threshold_from_validation

# Out-of-fold scores, so each training row gets a prediction from a model that never saw it.
def oof_probs(X, y, folds, seed):
    probabilities = np.full((len(y), 2), np.nan, dtype=np.float64)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (fit_idx, hold_idx) in enumerate(cv.split(X, y), start=1):
        t0 = time.perf_counter()
        clf = XGBClassifier(**PARAMS)
        clf.fit(X[fit_idx], y[fit_idx])

        probabilities[hold_idx] = clf.predict_proba(X[hold_idx])
        print(f'    OOF fold {fold}/{folds}: {len(hold_idx):,} held out; '
              f'{time.perf_counter()-t0:.1f}s', flush=True)
    # A bad fold here would affect everything downstream.
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid OOF probabilities')
    return probabilities

def get_cleanlab():
    try:
        from cleanlab.filter import find_label_issues
    except ImportError as exc:
        raise SystemExit('Install Cleanlab: python -m pip install cleanlab') from exc
    return find_label_issues

def evaluate(Xtr, ytr, keep, Xval, yval, Xtest, ytest, name, condition, seed, run_index):
    if len(np.unique(ytr[keep])) != 2:
        raise ValueError(f'{name}: fewer than two classes remain')
    model = XGBClassifier(**PARAMS)
    t0 = time.perf_counter()
    model.fit(Xtr[keep], ytr[keep])
    elapsed = time.perf_counter() - t0
    val_prob = model.predict_proba(Xval)[:, 1]

    threshold = threshold_from_validation(yval, val_prob, TARGET_FPR)
    val_fpr = float(np.mean(val_prob[yval == 0] >= threshold))
    if val_fpr > TARGET_FPR + 1e-10:
        raise AssertionError('Validation FPR constraint violated')
    # Threshold is picked before looking at the test predictions.
    test_prob = model.predict_proba(Xtest)[:, 1]
    pred = test_prob >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(ytest, pred, labels=[0, 1]).ravel())
    metrics = {
        'seed': seed, 'repeat': run_index, 'corruption': condition,
        'method': name, 'train_rows': int(keep.sum()),
        'removed_rows': int((~keep).sum()), 'train_seconds': elapsed,
        'threshold': float(threshold), 'validation_fpr': val_fpr,
        'test_auroc': float(roc_auc_score(ytest, test_prob)),
        'test_ap': float(average_precision_score(ytest, test_prob)),
        'test_precision': float(tp / (tp + fp)) if tp + fp else None,
        'test_recall': float(tp / (tp + fn)),
        'test_fpr': float(fp / (fp + tn)),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }
    print(f'    {name:18s} AUROC={metrics["test_auroc"]:.6f} '
          f'AP={metrics["test_ap"]:.6f} removed={metrics["removed_rows"]:,} '
          f'fit={elapsed:.1f}s', flush=True)
    return metrics, test_prob.astype(np.float32)

def safe_cache(cache_path, ids, y, folds, seed, X):
    'Reuse clean-label OOF scores only for matching inputs.'
    digest = hashlib.sha256()
    for key in ids.astype(str):
        digest.update(key.encode('utf-8'))
        digest.update(b'\x00')
    digest.update(np.asarray(y, dtype=np.int8).tobytes())
    digest.update(np.ascontiguousarray(X).view(np.uint8))
    fingerprint = digest.hexdigest()
    # Only reuse scores if the rows, labels, and features still match.
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as obj:
            if (str(obj['fingerprint'].item()) == fingerprint and
                    int(obj['folds'].item()) == folds and int(obj['seed'].item()) == seed and
                    obj['prob'].shape == (len(y), 2)):
                probs = obj['prob']
                if np.isfinite(probs).all():
                    print(f'  Reusing verified clean-label OOF probabilities: {cache_path}', flush=True)
                    return probs
    print('  Generating clean-label OOF probabilities for difficulty ranking...', flush=True)
    probs = oof_probs(X, y, folds, seed)

    np.savez_compressed(cache_path, prob=probs.astype(np.float32),
                        fingerprint=np.array(fingerprint), folds=np.array(folds), seed=np.array(seed))
    return probs

def choose_subgroup_feature(X, y, quotas, explicit_index=None, max_class_flip_fraction=0.5):
    'Select a training-only cohort with enough rows for each flip quota.'
    n, d = X.shape
    if explicit_index is not None and not 0 <= explicit_index < d:
        raise ValueError(f'--subgroup-feature-index must be in 0..{d-1}')
    candidates = [explicit_index] if explicit_index is not None else range(d)
    best = None
    for j in candidates:
        feature = X[:, j]
        threshold_options = [(th, np.flatnonzero(feature > th))
                             for th in dict.fromkeys((0., float(np.median(feature))))]
        for threshold, selected_rows in threshold_options:
            counts = np.bincount(y[selected_rows], minlength=2)
            if any(quotas[c] > int(np.floor(counts[c] * max_class_flip_fraction))
                   for c in (0, 1)):
                continue
            # Avoid a subgroup that covers nearly everyone.
            prevalence = len(selected_rows) / n
            if prevalence >= 0.80:
                continue
            key = (abs(prevalence - .25), j, threshold)
            if best is None or key < best[0]:
                best = (key, j, threshold, selected_rows.copy(), counts)
    if best is None:

        raise ValueError(
            f'No feasible subgroup for class corruption cap {max_class_flip_fraction:.0%} '
            f'and quotas={list(quotas)}. Use a lower --noise-rate, larger '
            ' --max-subgroup-class-flip-fraction (document the tradeoff), or select '
            'a different feature with --subgroup-feature-index. No flips performed.'
        )
    _, j, threshold, selected_rows, counts = best
    mask = np.zeros(n, dtype=bool)
    mask[selected_rows] = True
    return int(j), float(threshold), mask, counts

def make_boundary_pool(confidence, labels, quotas, multiplier, rng):
    'Sample harder training observations from a ranked pool.'
    parts, pools = [], []
    for c in (0, 1):
        group = np.flatnonzero(labels == c)
        order = np.lexsort((group, confidence[group]))
        pool_size = min(len(group), max(quotas[c], int(np.ceil(quotas[c] * multiplier))))
        pool = group[order[:pool_size]]
        pools.append(pool)
        parts.append(rng.choice(pool, size=quotas[c], replace=False))
    return np.concatenate(parts), pools

def detection_counts(flagged, injected):
    tp = int(np.sum(flagged & injected))
    fp = int(np.sum(flagged & ~injected))
    fn = int(np.sum(~flagged & injected))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {'flagged': int(flagged.sum()), 'known_flips': int(injected.sum()),
            'detected_flips': tp, 'false_flags_on_clean_labels': fp,
            'missed_flips': fn, 'detection_precision': p,
            'detection_recall': r, 'detection_f1': 2*p*r/(p+r) if p+r else 0.0}

def feature_name_from_file(root, dataset, index, expected_features):
    'Look up a feature name from the frozen partition metadata.'
    # EMBER stores feature names separately; the CSV datasets have headers.
    if dataset == 'EMBER2024':
        path = root / 'EMBER 2024' / 'features' / 'feature_columns.csv'
        if not path.exists():
            print(f'WARNING: feature-name mapping not found: {path}', flush=True)
            return None
        column_table = pd.read_csv(path)
        if 'feature' not in column_table or len(column_table) != expected_features:
            raise ValueError(f'Feature name map inconsistent with model matrix: {path}')
        return str(column_table.iloc[index]['feature'])
    if dataset in ('Droidware', 'VirusTotal-Quark-K5'):
        directory = root / ('Droidware' if dataset == 'Droidware' else 'virusTotalQuark') / 'splits'
        headers = []
        for split in ('train', 'validation', 'test'):
            path = directory / f'{split}.csv'
            columns = list(pd.read_csv(path, nrows=0).columns)
            features = [c for c in columns if c not in ('row_id', 'label')]
            headers.append(features)
        if not (headers[0] == headers[1] == headers[2]):
            raise ValueError(f'{dataset} train/validation/test feature column order differs')
        if len(headers[0]) != expected_features:
            raise ValueError(f'{dataset} CSV feature count differs from loaded matrix')
        return str(headers[0][index])
    return None

def summarize_subgroup(original_y, mask, quotas, feature_index, threshold, feature_name):
    c = np.bincount(original_y[mask], minlength=2)
    total = int(mask.sum())
    info = {
        'feature_index_zero_based': int(feature_index),
        'feature_index_one_based': int(feature_index) + 1,
        'source_feature_name': feature_name,
        'threshold': float(threshold),
        'subgroup_train_rows': total,
        'subgroup_prevalence': float(mask.mean()),
        'subgroup_original_benign': int(c[0]),
        'subgroup_original_malware': int(c[1]),
        'flips_in_subgroup': int(sum(quotas)),
        'subgroup_corruption_rate': float(sum(quotas) / total),
        'original_benign_corruption_rate_in_subgroup': float(quotas[0] / c[0]),
        'original_malware_corruption_rate_in_subgroup': float(quotas[1] / c[1]),
    }
    return info

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['EMBER2024', 'Droidware', 'VirusTotal-Quark-K5'], default='VirusTotal-Quark-K5')
    p.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    p.add_argument('--noise-rate', type=float, default=0.10)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--seed', type=int, default=4371)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--random-controls', type=int, default=1)
    p.add_argument('--force-recompute-difficulty', action='store_true')
    p.add_argument('--difficulty-mode', choices=['per-repeat', 'fixed'], default='per-repeat',
                   help='Default: recompute/cache clean-label OOF rankings for each repeat seed')
    p.add_argument('--boundary-pool-multiplier', type=float, default=2.0,
                   help='Sample each class quota from the hardest multiplier x quota rows; default 2')
    p.add_argument('--max-subgroup-class-flip-fraction', type=float, default=0.50,
                   help='Maximum fraction of either ORIGINAL class flipped within subgroup; default 0.50')
    p.add_argument('--subgroup-feature-index', type=int, default=None,
                   help='Optional zero-based feature column; otherwise auto-select by training prevalence')
    args = p.parse_args()
    if not (0 < args.noise_rate < 0.5) or args.folds < 2 or args.repeats < 1 or args.random_controls < 1 or args.boundary_pool_multiplier <= 1:
        p.error('Require 0 < noise-rate < .5; folds >= 2; repeats >= 1; random-controls >= 1; boundary-pool-multiplier > 1')
    if not 0 < args.max_subgroup_class_flip_fraction < 1:
        p.error('--max-subgroup-class-flip-fraction must be strictly between 0 and 1')
    root = args.project_root

    data = {}
    for part in ('train', 'validation', 'test'):
        X, y, ids = read_partition(root, args.dataset, part)
        verify_manifest(root, args.dataset, part, y, ids)
        data[part] = (X, y, ids.astype(str))
        print(f'{part}: {X.shape}, positive={int(y.sum()):,}', flush=True)
    X, true_y, train_ids = data['train']
    required_features = {'Droidware': 68, 'VirusTotal-Quark-K5': 35, 'EMBER2024': 691}
    if X.shape[1] != required_features[args.dataset]:
        raise ValueError(f'Expected {args.dataset} {required_features[args.dataset]} features, got {X.shape[1]}')

    Xv, yv, _ = data['validation']
    Xe, ye, test_ids = data['test']
    if len({data[part][0].shape[1] for part in ('train','validation','test')}) != 1:
        raise ValueError('Train/validation/test feature counts do not match')
    if np.bincount(true_y, minlength=2).min() < args.folds:
        raise ValueError('Too few rows per class for requested folds')
    # Rounded once, then split the flip budget by the original class proportions.
    budget = int(round(len(true_y) * args.noise_rate))
    if not 0 < budget < len(true_y):
        raise ValueError('Noise budget invalid')
    find_issues = get_cleanlab()
    result_dir = root / 'results' / 'synthetic_corruption'
    result_dir.mkdir(parents=True, exist_ok=True)

    def clean_difficulty_for_seed(s):
        cache = result_dir / f'{args.dataset}_clean_oof_f{args.folds}_seed{s}.npz'
        if args.force_recompute_difficulty and cache.exists():
            cache.unlink()
        probs = safe_cache(cache, train_ids, true_y, args.folds, s, X)
        return probs[np.arange(len(true_y)), true_y]


    if args.difficulty_mode == 'fixed':
        fixed_confidence = clean_difficulty_for_seed(args.seed)
    else:
        fixed_confidence = None
    print(f'Dataset: {args.dataset}; model: XGBoost; all evaluation splits frozen', flush=True)
    print(f'Noise budget: {budget:,}/{len(true_y):,} ({budget/len(true_y):.2%})', flush=True)
    print(f'Difficulty mode: {args.difficulty_mode}; rankings from clean-label TRAIN OOF only.', flush=True)

    class_sizes = np.bincount(true_y, minlength=2)
    budget0 = int(round(budget * class_sizes[0] / len(true_y)))
    quotas = [budget0, budget - budget0]
    subgroup_j, subgroup_threshold, subgroup_mask, subgroup_counts = choose_subgroup_feature(
        X, true_y, quotas, args.subgroup_feature_index, args.max_subgroup_class_flip_fraction)
    print(f'Subgroup definition: feat_{subgroup_j} > {subgroup_threshold:.6g}; '
          f'cohort size={int(subgroup_mask.sum()):,} '
          f'({subgroup_mask.mean():.1%} of train); '
          f'benign={int(subgroup_counts[0]):,}, malware={int(subgroup_counts[1]):,}', flush=True)
    print('Subgroup is a feature-defined TRAIN cohort; not an authenticated malware family.', flush=True)
    subgroup_name = feature_name_from_file(root, args.dataset, subgroup_j, X.shape[1])

    subgroup_info = summarize_subgroup(true_y, subgroup_mask, quotas, subgroup_j, subgroup_threshold, subgroup_name)
    print(f'Original extractor feature name: {subgroup_name or "UNAVAILABLE"}', flush=True)
    print(f'Subgroup class flip cap: {args.max_subgroup_class_flip_fraction:.0%} of each original class', flush=True)
    print(f'Subgroup noise concentration: {subgroup_info["subgroup_corruption_rate"]:.2%} of cohort; '
          f'benign={subgroup_info["original_benign_corruption_rate_in_subgroup"]:.2%}; '
          f'malware={subgroup_info["original_malware_corruption_rate_in_subgroup"]:.2%}', flush=True)

    all_rows, all_detection = [], []
    token = (f'rate{args.noise_rate:.3f}_seed{args.seed}_r{args.repeats}'
             f'_boundarypool{args.boundary_pool_multiplier:g}_'
             f'{args.difficulty_mode}_subgroup{str(subgroup_j)}_cap{args.max_subgroup_class_flip_fraction:.2f}_v6')
    assignments_path = result_dir / f'{args.dataset}_{token}_train_assignments.csv.gz'
    if assignments_path.exists():
        assignments_path.unlink()
    # Write assignments as we go rather than keeping all those rows in memory.
    assignment_header = True
    all_test_probs = []
    selection_history = {name: [] for name in ('random', 'boundary', 'subgroup')}
    for rep in range(args.repeats):
        seed = args.seed + rep
        clean_confidence = (fixed_confidence if fixed_confidence is not None
                            else clean_difficulty_for_seed(seed))
        rng = np.random.default_rng(seed)

        random_parts, subgroup_parts = [], []
        for c in (0, 1):
            group = np.flatnonzero(true_y == c)
            random_parts.append(rng.choice(group, size=quotas[c], replace=False))
            cohort_group = np.flatnonzero((true_y == c) & subgroup_mask)
            subgroup_parts.append(rng.choice(cohort_group, size=quotas[c], replace=False))
        random_flips = np.concatenate(random_parts)
        boundary_flips, boundary_pools = make_boundary_pool(
            clean_confidence, true_y, quotas, args.boundary_pool_multiplier, rng)
        subgroup_flips = np.concatenate(subgroup_parts)
        print(f'Flip quotas by ORIGINAL class: benign={quotas[0]:,}, malware={quotas[1]:,}', flush=True)
        for mechanism, flip_indices in (('random', random_flips),
                                        ('boundary', boundary_flips),
                                        ('subgroup', subgroup_flips)):
            if len(np.unique(flip_indices)) != budget:
                raise AssertionError(f'{mechanism}: flip selection not unique or wrong budget')
            if len(selection_history[mechanism]):
                previous = selection_history[mechanism][-1]
                overlap = int(np.intersect1d(flip_indices, previous).size)
                print(f'  {mechanism} selected-row overlap with previous repeat: '
                      f'{overlap:,}/{budget:,} ({overlap/budget:.1%})', flush=True)
            selection_history[mechanism].append(flip_indices.copy())
            print(f'\n=== repeat {rep+1}/{args.repeats}; {mechanism} corruption; seed={seed} ===', flush=True)

            injected = np.zeros(len(true_y), dtype=bool)
            injected[flip_indices] = True
            noisy_y = true_y.copy()
            noisy_y[injected] = 1 - noisy_y[injected]
            if int(np.sum(noisy_y != true_y)) != budget:
                raise AssertionError('Unexpected number of synthetic flips')
            print('  Generating noisy-label OOF probabilities...', flush=True)
            noisy_oof = oof_probs(X, noisy_y, args.folds, seed)

            flagged = np.asarray(find_issues(labels=noisy_y, pred_probs=noisy_oof,
                                            filter_by='prune_by_noise_rate'), dtype=bool)
            if flagged.shape != injected.shape:
                raise AssertionError('Invalid Cleanlab result shape')
            detection = detection_counts(flagged, injected)
            detection.update({'seed': seed, 'repeat': rep+1, 'corruption': mechanism,
                              'noise_rate': args.noise_rate})
            all_detection.append(detection)
            print(f'  Cleanlab flagged={detection["flagged"]:,}; '
                  f'precision={detection["detection_precision"]:.3f}, '
                  f'recall={detection["detection_recall"]:.3f}, '
                  f'false flags={detection["false_flags_on_clean_labels"]:,}', flush=True)

            assignments_frame = pd.DataFrame({
                'row_id': train_ids, 'seed': seed, 'repeat': rep+1,
                'corruption': mechanism, 'original_label': true_y,
                'corrupted_label': noisy_y, 'was_flipped': injected,
                'clean_label_oof_confidence': clean_confidence,
                'in_subgroup': subgroup_mask, 'subgroup_feature_index': subgroup_j,
                'subgroup_threshold': subgroup_threshold,
                'subgroup_feature_name': subgroup_name if subgroup_name is not None else '',
                'cleanlab_flagged': flagged,
            })
            assignments_frame.to_csv(assignments_path, mode='at', index=False,
                                     header=assignment_header, compression='gzip')
            assignment_header = False
            del assignments_frame
            # Uncleaned, detected-error removal, and oracle cases share the same test set.
            no_drops = np.ones(len(true_y), dtype=bool)
            cleanlab_keep = ~flagged
            oracle_keep = ~injected
            if not np.unique(noisy_y[cleanlab_keep]).size == 2:
                raise ValueError('Cleanlab removed a whole class')

            drops_by_class = [int(np.sum(flagged & (noisy_y == c))) for c in (0, 1)]
            cases = [('uncleaned', no_drops, noisy_y),
                     ('cleanlab', cleanlab_keep, noisy_y),
                     ('oracle_remove', oracle_keep, noisy_y),
                     ('oracle_correct', no_drops, true_y)]
            for j in range(args.random_controls):
                crng = np.random.default_rng(seed * 1000 + j + {'random': 0, 'boundary': 500, 'subgroup': 700}[mechanism])
                drop_parts = []
                for c in (0, 1):
                    group = np.flatnonzero(noisy_y == c)
                    drop_parts.append(crng.choice(group, size=drops_by_class[c], replace=False))
                matched_keep = np.ones(len(true_y), dtype=bool)
                matched_keep[np.concatenate(drop_parts)] = False
                cases.append((f'random_remove_{j+1}', matched_keep, noisy_y))

            for method, keep, fitted_labels in cases:
                metrics, prob = evaluate(X, fitted_labels, keep, Xv, yv, Xe, ye,
                                         method, mechanism, seed, rep+1)
                metrics['noise_rate'] = args.noise_rate
                metrics['corrupted_rows'] = budget
                metrics['cleanlab_detected_flips'] = detection['detected_flips']
                all_rows.append(metrics)
                all_test_probs.append((rep+1, seed, mechanism, method, prob))

            print('  Finished mechanism; frozen train/validation/test files unchanged.', flush=True)

    metrics_path = result_dir / f'{args.dataset}_{token}_metrics.csv'
    detection_path = result_dir / f'{args.dataset}_{token}_detection.csv'
    preds_path = result_dir / f'{args.dataset}_{token}_test_predictions.npz'
    summary_path = result_dir / f'{args.dataset}_{token}_summary.json'

    pd.DataFrame(all_rows).to_csv(metrics_path, index=False)
    pd.DataFrame(all_detection).to_csv(detection_path, index=False)
    np.savez_compressed(preds_path, row_id=test_ids, label=ye,
                        repeat=np.asarray([v[0] for v in all_test_probs]),
                        seed=np.asarray([v[1] for v in all_test_probs]),
                        corruption=np.asarray([v[2] for v in all_test_probs]),
                        method=np.asarray([v[3] for v in all_test_probs]),
                        probability=np.stack([v[4] for v in all_test_probs]))
    results = pd.DataFrame(all_rows)
    wide = results.pivot_table(index=['repeat','corruption'], columns='method', values='test_auroc')

    wide['delta_cleanlab_vs_uncleaned'] = wide['cleanlab'] - wide['uncleaned']
    wide['delta_cleanlab_vs_oracle'] = wide['cleanlab'] - wide['oracle_remove']
    wide['delta_cleanlab_vs_oracle_correct'] = wide['cleanlab'] - wide['oracle_correct']
    summary = {'dataset': args.dataset, 'noise_rate': args.noise_rate,
               'flips_per_condition': budget, 'repeats': args.repeats,
               'random_controls': args.random_controls, 'folds': args.folds,
               'seed': args.seed, 'model_params': PARAMS,
               'boundary_pool_multiplier': args.boundary_pool_multiplier,
               'subgroup_feature_index': subgroup_j,
               'subgroup_feature_name': subgroup_name,
               'subgroup_info': subgroup_info,
               'max_subgroup_class_flip_fraction': args.max_subgroup_class_flip_fraction,
               'difficulty_mode': args.difficulty_mode,
               'subgroup_threshold': subgroup_threshold,
               'subgroup_rows': int(subgroup_mask.sum()),
               'subgroup_class_counts': list(map(int, subgroup_counts)),
               'repeat_selected_flip_overlap': {key: [int(np.intersect1d(a, b).size) for a, b in zip(values[:-1], values[1:])] for key, values in selection_history.items()},
               'notes': ['Training-only corruption and detection; validation/test untouched.',
                         'Boundary samples independently each repeat from a clean-label OOF difficulty pool for that repeat seed.',
                         'When difficulty_mode=per-repeat, fold partitions and difficulty rank are re-estimated each repeat.',
                         'Subgroup targets samples from one fixed train-only feature-threshold cohort, selected without feature/label association scores.',
                         'Oracle remove excludes injected flips; oracle correct restores true labels for ALL rows.',
                         'Subgroup enforces cap on flipped fraction of either ORIGINAL class.',
                         'Independent experiments; do not merge these predictions into checkpoint scores.csv.',
                         'Boundary pool changes across repeats with per-repeat difficulty mode; subgroup definition fixed but chosen members vary.'],
               'mean_test_auroc': results.groupby(['corruption','method'])['test_auroc'].mean().unstack().to_dict(orient='index'),
               'mean_detection': pd.DataFrame(all_detection).groupby('corruption')[
                   ['detection_precision', 'detection_recall', 'detection_f1', 'false_flags_on_clean_labels']].mean().to_dict(orient='index')}

    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nDETECTION QUALITY (known injected errors):')
    print(pd.DataFrame(all_detection)[['corruption','repeat','flagged','detected_flips',
                                      'false_flags_on_clean_labels','detection_precision',
                                      'detection_recall','detection_f1']].to_string(index=False))
    print('\nAUROC COMPARISON:')
    print(wide.to_string(float_format=lambda a: f'{a:.6f}'))
    print('\nSaved:')
    for path in (metrics_path, detection_path, assignments_path, preds_path, summary_path):
        print(f'  {path}')
    print(f'Feature subgroup definition: feat_{subgroup_j} > {subgroup_threshold:.6g}; source={subgroup_name}')
    print('Original files, split.csv and scores.csv not modified.')

if __name__ == '__main__':
    main()
