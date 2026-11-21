"""Tiny FT-Transformer before/after OFFICIAL AQuA-component Cleanlab filtering.

Reuses the COSC 4371 project's frozen train/validation/test splits and synthetic
assignments, never edits their source files. The original AQuA benchmark saved
metrics but not per-row masks: this script runs AQuA's CleanLab again ONCE per
condition, checkpoints a fresh mask, and reuses that mask on subsequent runs.
Because AQuA's CV can be stochastic, these NEW masks need not exactly match
counts in the previous AQuA benchmark. They must not be represented as the
previous run's masks.

This is AQuA component integration in a custom experimental driver, not the
AQuA native experiment runner. The feature-token model is a small FT-Transformer.
For EMBER2024, training-only univariate feature selection limits attention cost.

Run from PROJECT/AQuA with .venv/Scripts/python.exe; put script in General/.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from dataLoader import PROJECT_ROOT, read_partition, verify_manifest
from benchmarkTinyFTTransformer import make_model, read_one_condition, seed_all

DATASETS = ('VirusTotal-Quark-K5', 'Droidware', 'EMBER2024')

MECHANISMS = ('random', 'boundary', 'subgroup')


def persist_json(path: Path, result: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.json.tmp')
    part.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(part, path)


def hash_vector(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def detect_using_aqua(project_root, x_train, noisy_labels, seed):
    """Calls actual official AQuA Aqdata and CleanLab modules; returns mask."""
    checkout = project_root / 'AQuA'
    if not (checkout / 'aqua' / 'data' / 'process_data.py').is_file():
        raise FileNotFoundError(f'Official AQuA checkout missing: {checkout}')
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    # AQuA's CleanLab implementation expects a sklearn-style classifier.
    # Reuse the exact wrapper from the previously validated AQuA benchmark.
    from runAquaMalwareExperiments import AQuACompatibleLR
    from aqua.data.process_data import Aqdata
    from aqua.models.cleaning_modules.cleanlab.cleanlab import CleanLab
    print(f'  AQuA cleaner: {sys.modules[CleanLab.__module__].__file__}', flush=True)
    aq = Aqdata(x_train, noisy_labels, noise_rate=0.0)
    cleaner = CleanLab(AQuACompatibleLR(C=1.0, max_iter=1000, random_state=seed))
    flags = np.asarray(cleaner.find_label_issues(aq), dtype=bool)
    if flags.shape != noisy_labels.shape:
        raise ValueError('AQuA detector produced wrong mask shape')
    return flags


def obtain_flags(project_root, mask_path, x_train, clean_y, noisy_y, seed, force=False):
    """Store the exact newly-generated AQuA flags used by transformer fits."""
    noisy_hash = hash_vector(noisy_y.astype('uint8'))
    if mask_path.exists() and not force:
        with np.load(mask_path, allow_pickle=False) as z:
            flags = z['flags'].astype(bool)
            saved_hash = str(z['noisy_y_sha256'].item())
        if len(flags) != len(noisy_y) or saved_hash != noisy_hash:
            raise ValueError(f'Stale or mismatched AQuA mask cache: {mask_path}')
        print(f'  Reusing saved AQuA mask ({int(flags.sum()):,} flags)', flush=True)
    else:
        t0 = time.perf_counter()
        flags = detect_using_aqua(project_root, x_train, noisy_y, seed)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        # Direct write is okay: existing checkpoint is never modified except
        # when --regenerate-masks is explicitly requested.
        np.savez_compressed(mask_path, flags=flags.astype('uint8'),
                            noisy_y_sha256=np.asarray(noisy_hash))
        print(f'  Saved newly generated AQuA mask: {flags.sum():,} flags; '
              f'{time.perf_counter()-t0:.1f}s', flush=True)
    injected = clean_y != noisy_y
    tp = int(np.sum(flags & injected)); fp = int(np.sum(flags & ~injected))
    precision = tp / int(flags.sum()) if flags.sum() else 0.0
    recall = tp / int(injected.sum()) if injected.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if np.all(flags) or not np.any(~flags):
        raise ValueError('AQuA returned no training rows to keep')
    return flags, dict(flagged=int(flags.sum()), injected=int(injected.sum()),
                       true_positive=tp, false_positive=fp,
                       detection_precision=precision, detection_recall=recall,
                       detection_f1=f1, mask_sha256=hash_vector(flags.astype('uint8')),
                       mask_origin='new_AQuA_CleanLab_run_saved_for_transformer')


def prepare_features(x_train, y_noisy, x_val, x_test, *, max_features):
    """Shared transformation for uncleaned and filtered models, train only."""
    n_features = x_train.shape[1]
    if max_features and max_features < n_features:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            selector = SelectKBest(f_classif, k=max_features)
            selector.fit(x_train, y_noisy)
        idx = np.flatnonzero(selector.get_support()).astype(int)
    else:
        idx = np.arange(n_features, dtype=int)
    xs = x_train[:, idx]
    vs = x_val[:, idx]
    ts = x_test[:, idx]
    scaler = StandardScaler()
    scaled_train = np.clip(scaler.fit_transform(xs), -5., 5.).astype('float32', copy=False)
    scaled_val = np.clip(scaler.transform(vs), -5., 5.).astype('float32', copy=False)
    scaled_test = np.clip(scaler.transform(ts), -5., 5.).astype('float32', copy=False)
    if not all(np.isfinite(a).all() for a in (scaled_train, scaled_val, scaled_test)):
        raise ValueError('Nonfinite transformed features')
    return scaled_train, scaled_val, scaled_test, idx


def train_one(x_fit, y_fit, x_val, y_val, x_test, y_test, args, seed, label):
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    seed_all(seed)

    model = make_model(x_fit.shape[1], args.width, args.heads, args.layers, args.dropout)
    parameter_count = sum(int(t.numel()) for t in model.parameters())
    fit_data = TensorDataset(torch.from_numpy(np.ascontiguousarray(x_fit)),
                             torch.from_numpy(np.asarray(y_fit, dtype='float32')))
    val_data = TensorDataset(torch.from_numpy(np.ascontiguousarray(x_val)),
                             torch.from_numpy(np.asarray(y_val, dtype='float32')))
    test_data = TensorDataset(torch.from_numpy(np.ascontiguousarray(x_test)),
                              torch.from_numpy(np.asarray(y_test, dtype='float32')))
    rng = torch.Generator().manual_seed(seed)

    # num_workers=0 avoids Windows subprocess import and memory duplication.
    fit_loader = DataLoader(fit_data, batch_size=args.batch_size, shuffle=True,
                            num_workers=0, generator=rng)
    val_loader = DataLoader(val_data, batch_size=args.batch_size * 2, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=args.batch_size * 2, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    def probabilities(loader):
        model.eval()
        preds = []
        with torch.inference_mode():
            for xb, _ in loader:
                preds.append(torch.sigmoid(model(xb)).cpu().numpy())
        return np.concatenate(preds)

    best_auc = -float('inf'); best_epoch = 0; best_state = None; bad_epochs = 0
    records = []; start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train(); train_loss = 0.; seen = 0
        for xb, yb in fit_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward(); optimizer.step()
            train_loss += float(loss.item()) * len(xb); seen += len(xb)
        val_pred = probabilities(val_loader)
        auc = float(roc_auc_score(y_val, val_pred))
        elapsed = time.perf_counter() - epoch_start
        records.append(dict(epoch=epoch, training_loss=train_loss / seen,
                            validation_auroc=auc, epoch_seconds=round(elapsed, 2)))
        print(f'    {label} epoch {epoch:02d}/{args.epochs}: '
              f'val_AUROC={auc:.5f} loss={train_loss/seen:.4f} {elapsed:.1f}s', flush=True)
        if auc > best_auc + args.min_delta:
            best_auc=auc; best_epoch=epoch
            best_state=copy.deepcopy(model.state_dict()); bad_epochs=0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f'    {label}: early stop; best epoch {best_epoch}', flush=True)
                break
    if best_state is None:
        raise RuntimeError('No valid model checkpoint')
    model.load_state_dict(best_state)
    test_prob = probabilities(test_loader)
    return dict(test_auroc=float(roc_auc_score(y_test, test_prob)),
                test_ap=float(average_precision_score(y_test, test_prob)),
                validation_auroc=best_auc, best_epoch=best_epoch,
                trained_epochs=len(records), parameter_count=parameter_count,
                train_rows=int(len(y_fit)), seconds=round(time.perf_counter()-start, 3),
                epoch_history=records), test_prob


def summarize(output_dir):
    records = [json.loads(p.read_text(encoding='utf-8'))
               for p in sorted(output_dir.glob('repeat*_*.json'))]
    rows = []
    for item in records:
        rows.append(dict(dataset=item['dataset'], noise_rate=item['noise_rate'],
                         repeat=item['repeat'], seed=item['seed'],
                         corruption=item['corruption'],
                         aqua_detection_precision=item['aqua_detection']['detection_precision'],
                         aqua_detection_recall=item['aqua_detection']['detection_recall'],
                         aqua_detection_f1=item['aqua_detection']['detection_f1'],
                         flagged=item['aqua_detection']['flagged'],
                         uncleaned_auroc=item['uncleaned']['test_auroc'],
                         filtered_auroc=item['aqua_filtered']['test_auroc'],
                         delta_auroc=item['delta_auroc'],
                         uncleaned_ap=item['uncleaned']['test_ap'],
                         filtered_ap=item['aqua_filtered']['test_ap'],
                         delta_ap=item['delta_ap'],
                         uncleaned_seconds=item['uncleaned']['seconds'],
                         filtered_seconds=item['aqua_filtered']['seconds']))
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_dir/'all_conditions.csv', index=False)
        df.groupby(['dataset','noise_rate','corruption'],as_index=False).mean(numeric_only=True).to_csv(
            output_dir/'means_by_corruption.csv',index=False)
        print('\nMean transformer metrics (completed conditions):')
        print(df.groupby(['dataset','noise_rate','corruption'])[
            ['uncleaned_auroc','filtered_auroc','delta_auroc']].mean().round(5).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=DATASETS)
    p.add_argument('--noise-rate', type=float, choices=(0.05,0.10), default=0.05)
    p.add_argument('--assignments', type=Path)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--mechanisms', nargs='+', choices=MECHANISMS, default=list(MECHANISMS))
    p.add_argument('--width', type=int, default=16)
    p.add_argument('--heads', type=int, default=2)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--max-features', type=int, default=96,
                   help='Max feature tokens; EMBER gets training-only selection, others unchanged')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=0.0001)
    p.add_argument('--min-delta', type=float, default=1e-5)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output-root', type=Path, default=PROJECT_ROOT/'results'/'tinyft_aqua')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--regenerate-masks', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if args.smoke_test:
        torch.set_num_threads(min(2,args.threads)); seed_all(4371)
        rng=np.random.default_rng(4371)
        x=rng.normal(size=(384, 35)).astype('float32')
        y=(x[:,0]+x[:,1]+rng.normal(size=len(x))*.6>0).astype('int8')
        class D: pass
        args.epochs=2; args.batch_size=96
        run, _ = train_one(x[:256],y[:256],x[256:320],y[256:320],x[320:],y[320:],args,4371,'smoke')
        print('SMOKE TEST PASSED:', json.dumps({k:run[k] for k in ('test_auroc','test_ap','trained_epochs','parameter_count')}))
        return
    if args.dataset is None or args.assignments is None:
        p.error('--dataset and --assignments are required without --smoke-test')
    if not (1 <= args.repeats <= 5):
        p.error('--repeats must be between 1 and 5')
    if args.width % args.heads != 0 or min(args.width,args.heads,args.layers,args.epochs,args.batch_size,args.patience,args.threads,args.max_features) < 1:
        p.error('Invalid model configuration')
    if args.regenerate_masks and not args.overwrite:
        p.error('--regenerate-masks requires --overwrite to avoid stale model results')
    torch.set_num_threads(args.threads)
    assignment = args.assignments.resolve(strict=True)
    expected_name = f'{args.dataset}_rate{args.noise_rate:.3f}_seed4371_r5_'
    if not assignment.name.startswith(expected_name) or not assignment.name.endswith('_train_assignments.csv.gz'):
        p.error('Assignment filename does not match dataset, noise rate, or five-seed frozen assignments')
    # Identity derived from assignment and model configuration, no conflating model variants.
    configuration = dict(dataset=args.dataset, noise_rate=args.noise_rate,
        file=str(assignment), size=assignment.stat().st_size,
        model='feature-token-FTTransformer', width=args.width, heads=args.heads,
        layers=args.layers,max_features=args.max_features,batch_size=args.batch_size,
        epochs=args.epochs,patience=args.patience,lr=args.lr,
        dropout=args.dropout,weight_decay=args.weight_decay,min_delta=args.min_delta,
        mask_method='aqua_component_cleanlab_lr_C1_maxiter1000')
    slug = hashlib.sha256(json.dumps(configuration,sort_keys=True).encode('utf-8')).hexdigest()[:10]
    out_dir = args.output_root/f'{args.dataset}_rate{args.noise_rate:.3f}_{slug}'
    out_dir.mkdir(parents=True,exist_ok=True)
    print('Outputs:',out_dir,flush=True)
    train_x, train_y, train_ids = read_partition(PROJECT_ROOT,args.dataset,'train')
    val_x, val_y, val_ids = read_partition(PROJECT_ROOT,args.dataset,'validation')
    test_x, test_y, test_ids = read_partition(PROJECT_ROOT,args.dataset,'test')
    for split, yy, ids in (('train',train_y,train_ids),('validation',val_y,val_ids),('test',test_y,test_ids)):
        verify_manifest(PROJECT_ROOT,args.dataset,split,yy,ids)
    print(f'Dataset {args.dataset}: train={train_x.shape}, validation={val_x.shape}, test={test_x.shape}',flush=True)
    # Masks persist independently from model configuration so future medium runs
    # can reuse EXACT same flagged rows.
    mask_id = hashlib.sha256((str(assignment)+'|'+str(assignment.stat().st_size)+'|AQuA-LR-1-1000').encode('utf8')).hexdigest()[:10]
    mask_dir = args.output_root/'aqua_masks'/f'{args.dataset}_rate{args.noise_rate:.3f}_{mask_id}'
    for repeat in range(1,args.repeats+1):
        seed = 4370+repeat
        for mechanism in args.mechanisms:
            out_json=out_dir/f'repeat{repeat}_{mechanism}.json'
            if out_json.exists() and not args.overwrite:
                print('SKIP existing:',out_json.name,flush=True)
                continue
            print(f'\n=== {args.dataset} {args.noise_rate:.0%} repeat {repeat}/{args.repeats} {mechanism} seed={seed} ===',flush=True)
            noisy_y=read_one_condition(assignment,train_ids,train_y,args.noise_rate,repeat,mechanism,seed).astype('int8')
            mask_path=mask_dir/f'repeat{repeat}_{mechanism}.npz'
            flags, detection=obtain_flags(PROJECT_ROOT,mask_path,train_x,noisy_y=noisy_y,
                                           clean_y=train_y,seed=seed,force=args.regenerate_masks)
            print(f'  Detection precision={detection["detection_precision"]:.2%} '
                  f'recall={detection["detection_recall"]:.2%}',flush=True)
            xtrain,xval,xtest,selected=prepare_features(train_x,noisy_y,val_x,test_x,max_features=args.max_features)
            if len(np.unique(noisy_y[~flags])) != 2:
                raise ValueError('AQuA filtered out an entire class')
            print(f'  Feature tokens: {len(selected)}; width={args.width}, layers={args.layers}',flush=True)
            unc, p_unc=train_one(xtrain,noisy_y,xval,val_y,xtest,test_y,args,seed,'uncleaned')
            fil, p_fil=train_one(xtrain[~flags],noisy_y[~flags],xval,val_y,xtest,test_y,args,seed,'aqua_filtered')
            preds_path=out_dir/f'repeat{repeat}_{mechanism}_test_predictions.npz'
            np.savez_compressed(preds_path, y_test=test_y, uncleaned=p_unc, aqua_filtered=p_fil)
            record=dict(framework='autonlab/AQuA',integration='official_AQuA_CleanLab_component_custom_runner',
                        dataset=args.dataset,noise_rate=args.noise_rate,repeat=repeat,seed=seed,corruption=mechanism,
                        assignment_path=str(assignment),aqua_mask_path=str(mask_path),
                        note='Masks regenerated by official AQuA, NOT necessarily identical to prior AQuA metrics ZIP',
                        aqua_detection=detection,selected_feature_indices=selected.tolist(),
                        uncleaned=unc,aqua_filtered=fil,
                        delta_auroc=fil['test_auroc']-unc['test_auroc'],
                        delta_ap=fil['test_ap']-unc['test_ap'],
                        prediction_path=str(preds_path),model_config=configuration)
            persist_json(out_json,record)
            print(f'  Saved {out_json.name}: uncleaned={unc["test_auroc"]:.5f}, '
                  f'filtered={fil["test_auroc"]:.5f}, delta={record["delta_auroc"]:+.5f}',flush=True)
            summarize(out_dir)
    summarize(out_dir)

    print('\nDONE:',out_dir,flush=True)


if __name__=='__main__':
    main()
