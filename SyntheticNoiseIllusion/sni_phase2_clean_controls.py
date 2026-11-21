'Find AQuA label issues and generate class-matched removal controls.'
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
GENERAL = PROJECT / 'General'
AQUA = PROJECT / 'AQuA'
for directory in (GENERAL, AQUA):
    if not directory.is_dir():
        raise SystemExit(f'Missing required directory: {directory}')
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from dataLoader import read_partition, verify_manifest

DATASETS = ('VirusTotal-Quark-K5', 'EMBER2024', 'Droidware')
MECHANISMS = ('random', 'boundary', 'subgroup')

def sha_array(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)

    return hashlib.sha256(array.tobytes()).hexdigest()

def source_fingerprint(ids: np.ndarray, labels: np.ndarray) -> str:
    digest = hashlib.sha256()
    for item in ids.astype(str):
        digest.update(item.encode('utf-8'))
        digest.update(b'\0')
    digest.update(np.ascontiguousarray(labels, dtype=np.uint8).tobytes())

    return digest.hexdigest()

def atomic_json(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')

    os.replace(temp, path)

def atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(path.name + '.tmp.npz')
    try:
        np.savez_compressed(temp, **arrays)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()

def matched_random_flags(noisy_y, aqua_flags, seed):
    rng = np.random.default_rng(seed)
    random_flags = np.zeros(len(noisy_y), dtype=bool)

    # Random control removes the same number of each observed class.
    for cls in (0, 1):
        candidates = np.flatnonzero(noisy_y == cls)
        count = int(np.sum(aqua_flags & (noisy_y == cls)))
        if count >= len(candidates):
            raise ValueError(f'AQuA would remove all class-{cls} observations')
        if count:
            random_flags[rng.choice(candidates, size=count, replace=False)] = True

    return random_flags

def check_masks(noisy_y, injected, aqua_flags, random_flags):
    n = len(noisy_y)
    if any(a.shape != (n,) for a in (injected, aqua_flags, random_flags)):
        raise ValueError('Inconsistent mask shapes')
    if np.sum(~aqua_flags) == 0:
        raise ValueError('AQuA removed the entire training set')
    per_class = {}
    for cls in (0, 1):
        n_aqua = int(np.sum(aqua_flags & (noisy_y == cls)))
        n_rand = int(np.sum(random_flags & (noisy_y == cls)))
        if n_aqua != n_rand:
            raise ValueError(f'Unmatched random-removal counts for observed class {cls}')
        if not np.any((noisy_y == cls) & ~aqua_flags):
            raise ValueError(f'AQuA removed all observed class {cls}')
        if not np.any((noisy_y == cls) & ~random_flags):
            raise ValueError(f'Random control removed all observed class {cls}')
        per_class[str(cls)] = n_aqua

    return per_class

def read_assignment(path, ids, y, fingerprint, expected_flips):
    with np.load(path, allow_pickle=False) as z:
        file_ids = z['row_id'].astype(str)
        original = z['original_y'].astype(np.int64)
        noisy = z['noisy_y'].astype(np.int64)
        injected = z['injected_flip'].astype(bool)
        saved_fp = str(z['source_fingerprint'].item())

    # Avoid reusing an assignment from a different frozen split.
    if saved_fp != fingerprint:
        raise ValueError(f'Phase 1 fingerprint differs from frozen train split: {path}')
    if not np.array_equal(file_ids, ids.astype(str)) or not np.array_equal(original, y):
        raise ValueError(f'Phase 1 row order/true labels differ from frozen train split: {path}')
    if not np.array_equal(injected, original != noisy):
        raise ValueError(f'Phase 1 corruption mask does not match labels: {path}')
    if not np.all(np.isin(noisy, [0, 1])) or int(injected.sum()) != expected_flips:
        raise ValueError(f'Invalid observed labels or injected flip budget: {path}')

    return noisy, injected

def evaluate_detection(flags, injected):
    tp = int(np.sum(flags & injected))
    fp = int(np.sum(flags & ~injected))
    fn = int(np.sum(~flags & injected))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(flagged=int(flags.sum()), injected=int(injected.sum()),
                true_positive_flips=tp, false_positive_flags=fp,
                missed_flips=fn, precision=precision, recall=recall, f1=f1)

def verify_saved(output_npz, output_json, expected_inputs, noisy, injected):
    record = json.loads(output_json.read_text(encoding='utf-8'))
    for key, expected in expected_inputs.items():
        if record.get(key) != expected:
            raise ValueError(f'Previously saved Phase 2 metadata differs for {key}: {output_json}')
    with np.load(output_npz, allow_pickle=False) as z:
        aqua_flags = z['aqua_flags'].astype(bool)
        random_flags = z['random_flags'].astype(bool)
        saved_noisy_sha = str(z['noisy_y_sha256'].item())
        saved_id_sha = str(z['row_ids_sha256'].item())
    if saved_noisy_sha != expected_inputs['noisy_y_sha256'] or saved_id_sha != expected_inputs['row_ids_sha256']:
        raise ValueError('Phase 2 cache fingerprint mismatch')
    per_class = check_masks(noisy, injected, aqua_flags, random_flags)
    if sha_array(aqua_flags.astype(np.uint8)) != record['aqua_mask_sha256']:
        raise ValueError('Saved AQuA mask hash mismatch')
    if sha_array(random_flags.astype(np.uint8)) != record['random_mask_sha256']:
        raise ValueError('Saved random mask hash mismatch')
    if per_class != record['removed_by_observed_class']:
        raise ValueError('Saved per-class counts mismatch')

    return record

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--rate', type=float, choices=(0.05,), default=0.05)
    parser.add_argument('--seed', type=int, default=4371)
    parser.add_argument('--mechanisms', nargs='+', choices=MECHANISMS, default=list(MECHANISMS))
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--max-iter', type=int, default=1000)
    parser.add_argument('--phase1-root', type=Path, default=PROJECT / 'SyntheticNoiseIllusion' / 'results' / 'phase1')
    parser.add_argument('--output-root', type=Path, default=PROJECT / 'SyntheticNoiseIllusion' / 'results' / 'phase2')

    args = parser.parse_args()
    if not 1 <= args.repeats <= 5 or args.C <= 0 or args.max_iter < 1:
        parser.error('Require repeats 1..5, C > 0, and max-iter >= 1')

    import sys as _sys
    from runAquaMalwareExperiments import AQuACompatibleLR
    from aqua.data.process_data import Aqdata
    from aqua.models.cleaning_modules.cleanlab.cleanlab import CleanLab

    x, y, ids = read_partition(PROJECT, args.dataset, 'train')
    verify_manifest(PROJECT, args.dataset, 'train', y, ids)
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    fingerprint = source_fingerprint(ids, y)
    n = len(y)
    budget = round(n * args.rate)
    phase1_dir = args.phase1_root / args.dataset / f'rate{args.rate:.3f}'
    output_dir = args.output_root / args.dataset / f'rate{args.rate:.3f}'

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Dataset={args.dataset}; train={x.shape}; flips per condition={budget:,}', flush=True)
    print(f'AQuA component={_sys.modules[CleanLab.__module__].__file__}', flush=True)
    records = []

    for repeat in range(1, args.repeats + 1):
        seed = args.seed + repeat - 1
        for mechanism in args.mechanisms:
            stem = f'repeat{repeat}_{mechanism}'
            phase1_npz = phase1_dir / f'{stem}.npz'
            phase1_json = phase1_dir / f'{stem}.json'
            if not phase1_npz.is_file() or not phase1_json.is_file():
                raise FileNotFoundError(f'Phase 1 input missing: {phase1_npz} / {phase1_json}')
            metadata = json.loads(phase1_json.read_text(encoding='utf-8'))
            if (metadata['dataset'] != args.dataset or metadata['mechanism'] != mechanism or
                    metadata['seed'] != seed or metadata['repeat'] != repeat or
                    metadata['noise_rate'] != args.rate or metadata['source_fingerprint'] != fingerprint):
                raise ValueError(f'Unexpected Phase 1 metadata for {stem}')

            noisy, injected = read_assignment(phase1_npz, ids, y, fingerprint, budget)
            input_info = dict(dataset=args.dataset, noise_rate=args.rate, repeat=repeat,
                              seed=seed, mechanism=mechanism,
                              source_fingerprint=fingerprint,
                              noisy_y_sha256=sha_array(noisy.astype(np.uint8)),
                              row_ids_sha256=sha_array(np.asarray(ids.astype(str), dtype='U')),
                              lr_C=args.C, lr_max_iter=args.max_iter,
                              random_control_seed=seed * 1000 + 33)
            out_npz = output_dir / f'{stem}.npz'

            out_json = output_dir / f'{stem}.json'
            if out_npz.exists() or out_json.exists():
                if not (out_npz.is_file() and out_json.is_file()):
                    raise RuntimeError(f'Partial existing Phase 2 output for {stem}; inspect manually')
                record = verify_saved(out_npz, out_json, input_info, noisy, injected)
                print(f'SKIP validated existing: {stem} (AQuA flags={record["detection"]["flagged"]:,})', flush=True)
            else:
                print(f'\n=== {args.dataset} {stem} seed={seed} ===', flush=True)
                start = time.perf_counter()
                aq = Aqdata(x, noisy, noise_rate=0.0)
                cleaner = CleanLab(AQuACompatibleLR(C=args.C, max_iter=args.max_iter, random_state=seed))
                aqua_flags = np.asarray(cleaner.find_label_issues(aq), dtype=bool)
                elapsed = time.perf_counter() - start
                if aqua_flags.shape != noisy.shape:
                    raise ValueError(f'AQuA returned incorrect mask size for {stem}')

                # Use AQuA's own cleaning call before saving the masks.
                aq.clean_data(aqua_flags)
                if len(aq.labels) != int((~aqua_flags).sum()):
                    raise ValueError('AQuA clean_data returned an unexpected number of rows')
                if not np.array_equal(np.asarray(aq.labels), noisy[~aqua_flags]):
                    raise ValueError('AQuA clean_data output does not match the saved mask')
                random_flags = matched_random_flags(noisy, aqua_flags, seed * 1000 + 33)

                per_class = check_masks(noisy, injected, aqua_flags, random_flags)
                detection = evaluate_detection(aqua_flags, injected)
                record = {**input_info,
                          'framework': 'autonlab/AQuA',
                          'integration': 'Official AQuA Aqdata + CleanLab components in a custom driver; not the native benchmark runner',
                          'aqua_component_file': str(Path(_sys.modules[CleanLab.__module__].__file__).resolve()),
                          'phase1_assignment': str(phase1_npz.resolve()),
                          'aqua_mask_sha256': sha_array(aqua_flags.astype(np.uint8)),
                          'random_mask_sha256': sha_array(random_flags.astype(np.uint8)),
                          'removed_by_observed_class': per_class,
                          'detection': detection, 'cleaning_seconds': round(elapsed, 3),
                          'control_definition': 'Remove same count per corrupted/observed label, uniformly without replacement; deterministic saved mask',
                          'training_stage': 'not_run'}
                atomic_npz(out_npz,
                           aqua_flags=aqua_flags.astype(np.uint8),
                           random_flags=random_flags.astype(np.uint8),
                           noisy_y_sha256=np.asarray(input_info['noisy_y_sha256']),
                           row_ids_sha256=np.asarray(input_info['row_ids_sha256']))
                atomic_json(out_json, record)
                verify_saved(out_npz, out_json, input_info, noisy, injected)
                print(f'  AQuA flagged={detection["flagged"]:,} '
                      f'precision={detection["precision"]:.2%} recall={detection["recall"]:.2%} '
                      f'matched removal={int(random_flags.sum()):,} per class={per_class} '
                      f'elapsed={elapsed:.1f}s', flush=True)
            records.append({**{k: record[k] for k in ('dataset', 'noise_rate', 'repeat', 'seed', 'mechanism')},
                            **record['detection'],
                            'aqua_mask_sha256': record['aqua_mask_sha256'],
                            'random_mask_sha256': record['random_mask_sha256'],
                            'npz': str(out_npz), 'metadata': str(out_json)})

    summary_path = output_dir / 'detection_summary.csv'
    pd.DataFrame(records).to_csv(summary_path, index=False)
    print(f'\nPHASE 2 COMPLETE: {len(records)} conditions -> {output_dir}', flush=True)
    print('AQuA and matched random-removal masks saved; no downstream models trained.', flush=True)

if __name__ == '__main__':
    main()
