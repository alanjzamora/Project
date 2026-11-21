'Generate reproducible training-label corruption for the frozen datasets.'
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
GENERAL = PROJECT / 'General'
if not GENERAL.is_dir():
    raise SystemExit(f'Expected existing Project/General directory: {GENERAL}')
sys.path.insert(0, str(GENERAL))
from dataLoader import read_partition, verify_manifest
from syntheticCorruption import (safe_cache, choose_subgroup_feature,
                                 make_boundary_pool, feature_name_from_file)

DATASETS = ('VirusTotal-Quark-K5', 'EMBER2024', 'Droidware')
MECHANISMS = ('random', 'boundary', 'subgroup')

def sha_bytes(data: bytes) -> str:

    return hashlib.sha256(data).hexdigest()

def digest_labels(ids, labels):
    digest = hashlib.sha256()
    for item in ids.astype(str):
        digest.update(item.encode('utf-8'))
        digest.update(b'\0')
    digest.update(np.ascontiguousarray(labels, dtype=np.uint8).tobytes())

    return digest.hexdigest()

def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

    os.replace(temp, path)

def make_flips(y, subgroup, confidence, quotas, *, seed, multiplier):
    rng = np.random.default_rng(seed)
    choices = {'random': [], 'subgroup': []}

    # Same flip budget for each class, regardless of the mechanism.
    for cls in (0, 1):
        candidates = np.flatnonzero(y == cls)
        choices['random'].append(rng.choice(candidates, size=quotas[cls], replace=False))
        group_candidates = np.flatnonzero((y == cls) & subgroup)
        choices['subgroup'].append(rng.choice(group_candidates, size=quotas[cls], replace=False))

    boundary, _ = make_boundary_pool(confidence, y, quotas, multiplier, rng)
    return {
        'random': np.concatenate(choices['random']),
        'boundary': boundary,
        'subgroup': np.concatenate(choices['subgroup'])
    }

def validate_npz(path, expected_fingerprint, n, budget, quotas):
    with np.load(path, allow_pickle=False) as z:
        fingerprint = str(z['source_fingerprint'].item())
        y = z['original_y'].astype(np.int8)
        noisy = z['noisy_y'].astype(np.int8)
        flags = z['injected_flip'].astype(bool)
        ids = z['row_id'].astype(str)
        if fingerprint != expected_fingerprint:
            raise ValueError(f'Stale input fingerprint in {path}')
        if any(len(a) != n for a in (y, noisy, flags, ids)):
            raise ValueError(f'Incorrect shape in {path}')
        if int(flags.sum()) != budget or not np.array_equal(flags, y != noisy):
            raise ValueError(f'Invalid flip budget or label consistency: {path}')
        for c in (0, 1):
            if int(np.sum(flags & (y == c))) != quotas[c]:
                raise ValueError(f'Invalid class quota in {path}')

    return True

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--rate', type=float, default=0.05, choices=(0.05,))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=4371)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--boundary-pool-multiplier', type=float, default=2.0)
    parser.add_argument('--max-subgroup-class-flip-fraction', type=float, default=0.5)
    parser.add_argument('--output-root', type=Path,
                        default=PROJECT/'SyntheticNoiseIllusion'/'results'/'phase1')

    args = parser.parse_args()
    if not 1 <= args.repeats <= 5 or args.folds < 2:
        parser.error('Require repeats 1..5 and folds >= 2')
    if args.boundary_pool_multiplier <= 1:
        parser.error('Require boundary pool multiplier > 1')
    if not 0 < args.max_subgroup_class_flip_fraction < 1:
        parser.error('Require subgroup class flip fraction between 0 and 1')

    root = PROJECT
    X, y, ids = read_partition(root, args.dataset, 'train')
    verify_manifest(root, args.dataset, 'train', y, ids)

    # Catch an unusable split before starting the OOF runs.
    if np.bincount(y, minlength=2).min() < args.folds:
        raise ValueError('Insufficient examples per class for OOF ranking')

    n = len(y)
    budget = round(n * args.rate)
    class_sizes = np.bincount(y, minlength=2)
    q0 = round(budget * class_sizes[0] / n)
    quotas = [int(q0), int(budget - q0)]

    source_fp = digest_labels(ids, y)
    cohort_col, cohort_threshold, cohort, cohort_counts = choose_subgroup_feature(
        X, y, quotas, explicit_index=None,
        max_class_flip_fraction=args.max_subgroup_class_flip_fraction)
    cohort_name = feature_name_from_file(root, args.dataset, cohort_col, X.shape[1])
    output = args.output_root / args.dataset / f'rate{args.rate:.3f}'

    output.mkdir(parents=True, exist_ok=True)
    cache_dir = output / 'oof_cache'
    cache_dir.mkdir(exist_ok=True)
    print(f'Dataset={args.dataset}; train={X.shape}; budget={budget} / {n}; class quotas={quotas}', flush=True)
    print(f'Subgroup feature[{cohort_col}]={cohort_name}; threshold>{cohort_threshold}; '
          f'cohort size={int(cohort.sum())}; class counts={cohort_counts.tolist()}', flush=True)

    summary = []
    for rep in range(1, args.repeats+1):
        seed = args.seed + rep - 1
        cache_file = cache_dir / f'clean_oof_seed{seed}_folds{args.folds}.npz'
        probs = safe_cache(cache_file, ids, y, args.folds, seed, X)

        confidence = probs[np.arange(n), y]
        for method, indices in make_flips(y, cohort, confidence, quotas, seed=seed,
                                         multiplier=args.boundary_pool_multiplier).items():
            flags = np.zeros(n, dtype=bool)
            flags[indices] = True
            if int(flags.sum()) != budget:
                raise AssertionError('Duplicate selected row or wrong noise budget')
            noisy = y.copy()

            noisy[flags] = 1 - noisy[flags]
            target = output / f'repeat{rep}_{method}.npz'
            meta_file = output / f'repeat{rep}_{method}.json'
            settings = dict(dataset=args.dataset, noise_rate=args.rate, seed=seed, repeat=rep,
                            mechanism=method, folds=args.folds, source_fingerprint=source_fp,
                            train_rows=n, injected_flips=budget, quotas_by_original_class=quotas,
                            boundary_pool_multiplier=args.boundary_pool_multiplier,
                            subgroup_feature_index=cohort_col, subgroup_feature_name=cohort_name,
                            subgroup_threshold=cohort_threshold, subgroup_size=int(cohort.sum()),
                            subgroup_max_class_flip_fraction=args.max_subgroup_class_flip_fraction,
                            injection_definition='feature-selected subgroup and clean OOF hard-example pool; synthetic, not natural errors')

            # Existing outputs are checked instead of being silently replaced.
            if target.exists() or meta_file.exists():
                if not (target.exists() and meta_file.exists()):
                    raise RuntimeError(f'Partial previous output: {target} and {meta_file}')
                old = json.loads(meta_file.read_text(encoding='utf-8'))
                if old != settings:
                    raise RuntimeError(f'Existing experiment metadata differs: {meta_file}')
                validate_npz(target, source_fp, n, budget, quotas)
                with np.load(target, allow_pickle=False) as z:
                    if not np.array_equal(z['injected_flip'].astype(bool), flags):
                        raise RuntimeError(f'Existing flip selection differs: {target}')
                print(f'SKIP validated existing: {target.name}', flush=True)
            else:
                np.savez_compressed(target, row_id=ids.astype(str), original_y=y,
                                    noisy_y=noisy, injected_flip=flags.astype(np.uint8),
                                    source_fingerprint=np.asarray(source_fp),
                                    clean_oof_confidence=confidence.astype(np.float32),
                                    in_feature_subgroup=cohort.astype(np.uint8))
                atomic_json(meta_file, settings)
                validate_npz(target, source_fp, n, budget, quotas)
                print(f'SAVED: {target.name} ({budget:,} flips)', flush=True)
            summary.append(dict(dataset=args.dataset, noise_rate=args.rate,
                                seed=seed, repeat=rep, corruption=method,
                                train_rows=n, injected_flips=budget,
                                npz=str(target), metadata=str(meta_file)))

    pd.DataFrame(summary).to_csv(output/'manifest.csv', index=False)
    print(f'\nPHASE 1 COMPLETE: {len(summary)} conditions -> {output}', flush=True)
    print('No AQuA cleaning or downstream classifier training was performed.')

if __name__ == '__main__':
    main()
