
#Check for exact cross-split duplicates under each training treatment
from __future__ import annotations
import argparse
import csv
import hashlib
import json

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
GENERAL = PROJECT / 'General'
for folder in (HERE, GENERAL):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
from dataLoader import read_partition, verify_manifest
from sni_phase2_clean_controls import source_fingerprint, read_assignment
from sni_phase3_train import read_saved_masks

def fingerprints(x: np.ndarray, y: np.ndarray):
    x = np.asarray(x, dtype='<f4', order='C')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite numeric features; cannot compare exact rows')

    feature_keys = [hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in x]
    labeled_keys = [hashlib.blake2b(key + bytes([int(label)]), digest_size=16).digest()
                    for key, label in zip(feature_keys, y)]
    return feature_keys, labeled_keys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['VirusTotal-Quark-K5','EMBER2024','Droidware'],
                   default='VirusTotal-Quark-K5')
    p.add_argument('--repeat', type=int, choices=[1,2,3], default=1)
    p.add_argument('--mechanism', choices=['random','boundary','subgroup'], default='random')
    p.add_argument('--rate', type=float, default=0.05)
    p.add_argument('--output', type=Path, default=HERE/'results'/'checkpoint_validation_pilot'/'leakage_audit.csv')
    args = p.parse_args()

    label = f'repeat{args.repeat}_{args.mechanism}'
    rate = f'rate{args.rate:.3f}'
    X, y, ids = read_partition(PROJECT, args.dataset, 'train')
    V, vy, vids = read_partition(PROJECT, args.dataset, 'validation')
    T, ty, tids = read_partition(PROJECT, args.dataset, 'test')

    for split, yy, ii in [('train',y,ids),('validation',vy,vids),('test',ty,tids)]:
        verify_manifest(PROJECT, args.dataset, split, yy, ii)
    if X.shape[1] != V.shape[1] or V.shape[1] != T.shape[1]:
        raise ValueError('Cannot compare unequal feature dimensions')
    if len(set(ids.astype(str)) & (set(vids.astype(str)) | set(tids.astype(str)))):
        raise ValueError('Training row IDs overlap validation/test IDs')
    p1dir=HERE/'results'/'phase1'/args.dataset/rate
    p2dir=HERE/'results'/'phase2'/args.dataset/rate
    fp=source_fingerprint(ids,y)
    noisy, injected=read_assignment(p1dir/f'{label}.npz',ids,y,fp,round(len(y)*args.rate))
    aqua, random_flags, _ = read_saved_masks(p2dir/f'{label}.npz',p2dir/f'{label}.json',noisy,injected,ids)

    print('Hashing train/validation/test feature rows (may require some memory)...',flush=True)
    train_feat, train_labeled=fingerprints(X,y)
    val_feat, val_labeled=fingerprints(V,vy)
    test_feat, test_labeled=fingerprints(T,ty)
    val_feat_set,val_labeled_set=set(val_feat),set(val_labeled)
    test_feat_set,test_labeled_set=set(test_feat),set(test_labeled)
    masks={'uncleaned':np.zeros(len(y),dtype=bool), 'aqua_filtered':aqua,
           'random_removed':random_flags}
    records=[]
    for method, removed in masks.items():
        keep=np.flatnonzero(~removed)
        row={
          'dataset':args.dataset,'condition':label,'method':method,
          'train_rows':int(len(keep)),'removed_rows':int(removed.sum()),
          'train_duplicates_validation_features_and_true_label':sum(train_labeled[i] in val_labeled_set for i in keep),
          'train_duplicates_test_features_and_true_label':sum(train_labeled[i] in test_labeled_set for i in keep),
          'train_duplicates_validation_features_only':sum(train_feat[i] in val_feat_set for i in keep),
          'train_duplicates_test_features_only':sum(train_feat[i] in test_feat_set for i in keep),
        }
        records.append(row)
        print(f'{method}: train={row["train_rows"]:,}; '
              f'val duplicated (features+true label)={row["train_duplicates_validation_features_and_true_label"]}; '
              f'test duplicated (features+true label)={row["train_duplicates_test_features_and_true_label"]}; '
              f'feature-only matches val={row["train_duplicates_validation_features_only"]}, '
              f'test={row["train_duplicates_test_features_only"]}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)
    print(f'WROTE {args.output.resolve()}')
    if any(r['train_duplicates_validation_features_and_true_label'] or
           r['train_duplicates_test_features_and_true_label'] for r in records):
        print('ATTENTION: nonzero cross-split exact matches. Investigate before reporting zero leakage.')

    print('Comparison definition: identical float32 feature vector and ORIGINAL true label; '
          'separate feature-only counts provided. This does not check near-duplicates, '
          'related entities, or cross-dataset schema alignment.')

if __name__=='__main__':
    main()
