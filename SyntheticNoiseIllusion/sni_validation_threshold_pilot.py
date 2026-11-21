'Run the validation-calibrated checkpoint pilot and export checker files.'
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
GENERAL = PROJECT / 'General'
for folder in (HERE, GENERAL):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from dataLoader import read_partition
from sni_phase2_clean_controls import read_assignment, source_fingerprint, check_masks, sha_array
from sni_phase3_train import prepare_ft_features, read_saved_masks

MODELS = ('LogisticRegression', 'TinyFTTransformer')
METHODS = ('uncleaned', 'aqua_filtered', 'random_removed')

def validation_threshold(labels, probabilities, max_fpr=0.05):
    fpr, tpr, thresholds = roc_curve(labels, probabilities, drop_intermediate=False)
    feasible = np.flatnonzero(fpr <= max_fpr + 1e-12)
    if len(feasible) == 0:
        raise ValueError('No validation ROC threshold can meet the requested FPR')
    best_recall = np.max(tpr[feasible])
    tied = feasible[np.isclose(tpr[feasible], best_recall, atol=1e-12, rtol=0)]

    chosen = int(tied[0])
    threshold = float(thresholds[chosen])
    if not np.isfinite(threshold):

        threshold = float(np.nextafter(np.max(probabilities), np.inf))
    pred = (probabilities >= threshold).astype(int)
    actual_fpr = float(np.mean(pred[labels == 0]))
    actual_rec = float(np.mean(pred[labels == 1]))
    if actual_fpr > max_fpr + 1e-12:
        raise ValueError(f'Validation FPR cap violated: {actual_fpr}')
    return threshold, actual_fpr, actual_rec

def fit_lr(x_fit, y_fit, x_val, x_test, seed):
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=1., max_iter=2000, solver='lbfgs', random_state=seed))
    start = time.perf_counter()
    model.fit(x_fit, y_fit)
    return (model.predict_proba(x_val)[:, 1].astype(float),
            model.predict_proba(x_test)[:, 1].astype(float),
            {'seconds': round(time.perf_counter() - start, 2),
             'n_iter': int(np.max(model[-1].n_iter_))})

def fit_ft(x_fit, y_fit, x_val, y_val, x_test, seed, args, desc):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from benchmarkTinyFTTransformer import make_model, seed_all

    seed_all(seed)
    model = make_model(x_fit.shape[1], args.width, args.heads, args.layers, args.dropout)
    fit_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x_fit)),
                           torch.from_numpy(np.asarray(y_fit, dtype='float32')))
    val_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x_val)),
                           torch.from_numpy(np.asarray(y_val, dtype='float32')))
    test_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x_test)))
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(fit_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size*2, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size*2, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    def probabilities(loader):
        model.eval()
        output = []
        with torch.inference_mode():
            for batch in loader:
                x = batch[0]
                output.append(torch.sigmoid(model(x)).cpu().numpy())
        return np.concatenate(output).astype(float)

    best_auc, best_epoch, best_state, bad_epochs = -float('inf'), 0, None, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, seen = 0., 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
            seen += len(xb)
        valid_prob = probabilities(val_loader)
        auc = float(roc_auc_score(y_val, valid_prob))
        print(f'  {desc}: epoch {epoch:02d}/{args.epochs} val_AUROC={auc:.5f}', flush=True)
        if auc > best_auc + args.min_delta:
            best_auc, best_epoch = auc, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f'  {desc}: early stopping at epoch {epoch} (best {best_epoch})', flush=True)
                break
    if best_state is None:
        raise ValueError('No trained transformer checkpoint')
    model.load_state_dict(best_state)
    return probabilities(val_loader), probabilities(test_loader), {
        'best_epoch': best_epoch, 'validation_auroc': best_auc,
        'seconds': round(time.perf_counter() - started, 2),
        'trained_epochs': epoch}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('VirusTotal-Quark-K5', 'EMBER2024', 'Droidware'), default='VirusTotal-Quark-K5')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--mechanism', choices=('random', 'boundary', 'subgroup'), default='random')
    p.add_argument('--max-fpr', type=float, default=0.05)
    p.add_argument('--error-seed', type=int, default=20261120)
    p.add_argument('--confidence-cutoff', type=float, default=0.75)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--patience', type=int, default=4)
    p.add_argument('--width', type=int, default=16)
    p.add_argument('--heads', type=int, default=2)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=0.0001)
    p.add_argument('--min-delta', type=float, default=1e-5)
    p.add_argument('--max-features', type=int, default=96)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out-dir', type=Path, default=HERE/'results'/'checkpoint_validation_pilot')
    args = p.parse_args()
    if not 0 < args.max_fpr < 1 or not .5 < args.confidence_cutoff < 1 or args.repeat < 1:
        p.error('Invalid FPR/cutoff/repeat values')
    import torch
    torch.set_num_threads(args.threads)
    seed = 4371 + args.repeat - 1
    stem = f'repeat{args.repeat}_{args.mechanism}'
    phase1 = HERE / 'results' / 'phase1' / args.dataset / 'rate0.050' / f'{stem}.npz'
    phase2 = HERE / 'results' / 'phase2' / args.dataset / 'rate0.050' / f'{stem}.npz'
    phase2_meta = phase2.with_suffix('.json')
    for path in (phase1, phase2, phase2_meta):
        if not path.is_file():
            raise FileNotFoundError(f'Missing input: {path}')

    x_train, y_train, ids_train = read_partition(PROJECT, args.dataset, 'train')
    x_val, y_val, ids_val = read_partition(PROJECT, args.dataset, 'validation')
    x_test, y_test, ids_test = read_partition(PROJECT, args.dataset, 'test')
    noisy, injected = read_assignment(phase1, ids_train, y_train,
                                      source_fingerprint(ids_train, y_train),
                                      round(len(y_train) * 0.05))
    aqua_flags, random_flags, meta = read_saved_masks(phase2, phase2_meta, noisy, injected, ids_train)
    flags = {'uncleaned': np.zeros(len(noisy), dtype=bool),
             'aqua_filtered': aqua_flags, 'random_removed': random_flags}
    ft_data = prepare_ft_features(x_train, noisy, x_val, x_test, args.max_features)
    tx, vx, ex, feature_idx = ft_data

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    original_manifest = pd.read_csv(PROJECT / 'split.csv', dtype={'row_id':str, 'dataset':str, 'split':str})
    split = original_manifest.loc[original_manifest.dataset == args.dataset,
                                  ['row_id','dataset','split','label']].copy()
    test_manifest = split.loc[split.split == 'test'].set_index('row_id')
    if set(ids_test.astype(str)) != set(test_manifest.index):
        raise ValueError('Test IDs differ from saved split.csv')
    scores, thresholds, row_metadata = [], [], []
    chosen_errors = None

    for model in MODELS:
        for method in METHODS:
            keep = ~flags[method]
            desc = f'{model}/{method}'
            print(f'RUN {desc} (train rows={int(keep.sum()):,})', flush=True)
            if model == 'LogisticRegression':
                val_prob, test_prob, details = fit_lr(x_train[keep], noisy[keep], x_val, x_test, seed)
            else:
                val_prob, test_prob, details = fit_ft(tx[keep], noisy[keep], vx, y_val, ex,
                                                      seed, args, desc)
            threshold, val_fpr, val_recall = validation_threshold(y_val, val_prob, args.max_fpr)
            auroc = float(roc_auc_score(y_test, test_prob))
            ap = float(average_precision_score(y_test, test_prob))
            column = f'{args.dataset}|{model}|{args.mechanism}|rate0.05|seed{seed}'
            record = dict(model=model, method=method, seed=seed, column=column,
                          threshold=threshold, val_fpr=val_fpr, val_recall=val_recall,
                          test_auroc=auroc, test_ap=ap, train_rows=int(keep.sum()),
                          model_details=details, phase1=str(phase1), phase2=str(phase2),
                          aqua_mask_sha256=meta['aqua_mask_sha256'],
                          random_mask_sha256=meta['random_mask_sha256'])
            row_metadata.append(record)
            scores.append(pd.DataFrame({'row_id': ids_test.astype(str), 'value':method,
                                        'column':column, 'label':y_test.astype(int),
                                        'score':test_prob, 'threshold':threshold}))
            np.savez_compressed(out / f'{model}_{method}_validation_predictions.npz',
                                row_id=ids_val.astype(str), label=y_val.astype('int8'), score=val_prob)
            np.savez_compressed(out / f'{model}_{method}_test_predictions.npz',
                                row_id=ids_test.astype(str), label=y_test.astype('int8'), score=test_prob)
            print(f'  TEST AUROC={auroc:.5f}; validation threshold={threshold:.6f}; '
                  f'validation FPR={val_fpr:.4f}, recall={val_recall:.4f}', flush=True)
            if model == 'TinyFTTransformer' and method == 'aqua_filtered':
                chosen_errors = (column, threshold, test_prob)

    if chosen_errors is None:
        raise RuntimeError('No designated error-analysis model')
    all_scores = pd.concat(scores, ignore_index=True)
    column, threshold, err_prob = chosen_errors
    pred = (err_prob >= threshold).astype(int)
    fp = np.flatnonzero((y_test == 0) & (pred == 1))
    fn = np.flatnonzero((y_test == 1) & (pred == 0))
    rng = np.random.default_rng(args.error_seed)
    fp_sample = rng.choice(fp, size=min(10, len(fp)), replace=False)
    fn_sample = rng.choice(fn, size=min(10, len(fn)), replace=False)
    idx = np.r_[fp_sample, fn_sample]
    wrong_confidence = np.where(y_test[idx] == 0, err_prob[idx], 1 - err_prob[idx])
    categories = np.where(wrong_confidence >= args.confidence_cutoff,
                          'confident_wrong_prediction', 'near_threshold_wrong_prediction')
    errors = pd.DataFrame({'row_id':ids_test.astype(str)[idx],
                           'value':'aqua_filtered','column':column,'category':categories})
    split.to_csv(out/'split.csv', index=False)
    all_scores.to_csv(out/'scores.csv', index=False)
    errors.to_csv(out/'errors.csv', index=False)
    pd.DataFrame([{**{k:v for k,v in rec.items() if k!='model_details'},
                   **{f'detail_{k}':v for k,v in rec['model_details'].items()}}
                  for rec in row_metadata]).to_csv(out/'threshold_details.csv', index=False)
    (out/'model_metadata.json').write_text(json.dumps(row_metadata, indent=2), encoding='utf8')
    (out/'sampling_metadata.json').write_text(json.dumps({
        'random_seed':args.error_seed,'error_value':'aqua_filtered',
        'error_column':column,'available_fp':int(len(fp)),'available_fn':int(len(fn)),
        'sampled_fp':int(len(fp_sample)),'sampled_fn':int(len(fn_sample)),
        'confidence_rule':f'predicted-class probability >= {args.confidence_cutoff}',
        'category_table':errors.groupby('category').size().to_dict(),
        'note':'FP/FN selected uniformly at random before assigning confidence categories'
    },indent=2), encoding='utf8')
    print(f'COMPLETE: {out}; split={len(split):,}, scores={len(all_scores):,}, errors={len(errors)}', flush=True)
    print('Run the professor\'s checker on this NEW directory; old pilot results remain unchanged.')

if __name__ == '__main__':
    main()
