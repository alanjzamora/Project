"""Consolidate COSC 4371 final 5% Phase 3 per-test prediction .npz files.

Example (Windows PowerShell from project root):
  python build_final_scores.py --project-root . --split combined_split.csv --output final_submission

Requires: numpy, pandas, scikit-learn. Does NOT retrain models or invent missing predictions.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

DATASETS = ('Droidware', 'EMBER2024', 'VirusTotal-Quark-K5')
MODELS = ('LogisticRegression', 'TinyFTTransformer', 'XGBoost')
MECHANISMS = ('random', 'boundary', 'subgroup')
METHODS = ('uncleaned', 'aqua_filtered', 'random_removed')
SEEDS = (4371, 4372, 4373)
CONFIGS = {'XGBoost': 'c64b04901354', 'LogisticRegression': '78ee1e977f79', 'TinyFTTransformer': '78ee1e977f79'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, required=True,
                   help='Project root containing SyntheticNoiseIllusion/results')
    p.add_argument('--split', type=Path, required=True,
                   help='Combined split.csv (all datasets) OR any complete split.csv with the three final datasets')
    p.add_argument('--output', type=Path, default=Path('final_submission'))
    p.add_argument('--allow-partial', action='store_true',
                   help='Write a partial scores file for diagnosis only; NOT for final submission')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    root = a.project_root.resolve() / 'SyntheticNoiseIllusion' / 'results'
    split = pd.read_csv(a.split, dtype={'row_id': str})
    required = {'row_id', 'dataset', 'split', 'label'}
    if not required.issubset(split.columns):
        sys.exit(f'split file must contain {sorted(required)}')
    split = split.loc[split.dataset.isin(DATASETS), ['row_id','dataset','split','label']].copy()
    if split.row_id.duplicated().any():
        sys.exit('split has duplicate row IDs')
    tests = {}
    for dataset in DATASETS:
        t = split.loc[(split.dataset == dataset)&(split.split == 'test')].copy()
        if t.empty or t.label.nunique() != 2:
            sys.exit(f'Missing/invalid test partition for {dataset}')
        tests[dataset] = t.set_index('row_id')['label']
    split.to_csv(a.output / 'split.csv', index=False)
    columns = ['row_id','value','column','label','score','threshold']
    reports=[]
    found=0
    csv_path = a.output/'scores.csv'
    # Stream to CSV to avoid retaining millions of rows in RAM
    with open(csv_path,'w',encoding='utf-8',newline='') as f:
        f.write(','.join(columns)+'\n')
        for dataset in DATASETS:
            for model in MODELS:
                config = CONFIGS[model]
                folder = 'phase3_xgboost' if model == 'XGBoost' else 'phase3'
                base = root / folder / config / dataset / 'rate0.050'
                summary_path = base/'model_summary.csv'
                if not summary_path.is_file():
                    for repeat in range(1,4):
                        for mechanism in MECHANISMS:
                            for method in METHODS:
                                reports.append(dict(dataset=dataset,model=model,repeat=repeat,mechanism=mechanism,method=method,status='MISSING_SUMMARY',path=str(summary_path)))
                    continue
                summary = pd.read_csv(summary_path)
                summary = summary.loc[summary.model == model].copy()
                for repeat in range(1,4):
                    for mechanism in MECHANISMS:
                        for method in METHODS:
                            sel = summary.loc[(summary.repeat == repeat)&(summary.mechanism == mechanism)&(summary.method == method)]
                            prediction_path = base / f'repeat{repeat}_{mechanism}' / f'{model}_{method}_predictions.npz'
                            info = dict(dataset=dataset,model=model,repeat=repeat,seed=SEEDS[repeat-1],mechanism=mechanism,method=method,path=str(prediction_path))
                            if len(sel) != 1:
                                reports.append({**info,'status':'MISSING_OR_DUPLICATE_SUMMARY_ROW'}); continue
                            record=sel.iloc[0]
                            if abs(float(record.noise_rate)-0.05) > 1e-8 or int(record.seed)!=SEEDS[repeat-1]:
                                reports.append({**info,'status':'SUMMARY_RATE_OR_SEED_MISMATCH'});continue
                            if not prediction_path.is_file():
                                reports.append({**info,'status':'MISSING_PREDICTIONS'});continue
                            try:
                                with np.load(prediction_path,allow_pickle=False) as npz:
                                    if not {'row_id','label','score'}.issubset(npz.files):
                                        raise ValueError(f'Unexpected npz keys {npz.files}')
                                    ids=npz['row_id'].astype(str)
                                    label=npz['label'].astype(int)
                                    score=npz['score'].astype(float)
                                target=tests[dataset]
                                if len(ids)!=len(target) or len(ids)!=int(record.test_rows):
                                    raise ValueError('prediction count differs from expected test rows')
                                if len(set(ids))!=len(ids) or set(ids)!=set(target.index):
                                    raise ValueError('prediction test IDs differ from frozen test IDs')
                                if not np.array_equal(label,target.loc[ids].to_numpy(dtype=int)):
                                    raise ValueError('prediction labels differ from frozen test labels')
                                if not np.isfinite(score).all() or np.min(score)<0 or np.max(score)>1:
                                    raise ValueError('scores are not valid probabilities')
                                auroc=roc_auc_score(label,score)
                                ap=average_precision_score(label,score)
                                if abs(auroc-float(record.test_auroc))>1e-6 or abs(ap-float(record.test_ap))>1e-6:
                                    raise ValueError(f'metric mismatch AUROC {auroc:.9f} vs {float(record.test_auroc):.9f}, AP {ap:.9f} vs {float(record.test_ap):.9f}')
                                column=f'{dataset}|{model}|{mechanism}|rate0.05|seed{SEEDS[repeat-1]}'
                                out=pd.DataFrame({'row_id':ids,'value':method,'column':column,'label':label,'score':score,'threshold':float(record.threshold)})
                                out.to_csv(f,index=False,header=False,float_format='%.17g')
                                found+=1
                                reports.append({**info,'status':'VERIFIED','test_rows':len(ids),'AUROC':auroc,'AP':ap})
                            except Exception as exc:
                                reports.append({**info,'status':'ERROR: '+str(exc)})
    report=pd.DataFrame(reports)
    report.to_csv(a.output/'consolidation_audit.csv',index=False)
    print(report.status.value_counts().to_string())
    print(f'Verified prediction files: {found}/243')
    print(f'Output folder: {a.output.resolve()}')
    if found!=243:
        if not a.allow_partial:
            csv_path.unlink(missing_ok=True)
            print('INCOMPLETE: scores.csv deleted because it would falsely imply all final predictions are present.')
            print('Missing/error details: consolidation_audit.csv. Locate/copy those original .npz files and rerun.')
            sys.exit(2)
        print('WARNING: Partial diagnostic scores.csv. DO NOT SUBMIT as final comparison.')
    print('Consolidation complete. Next, run General/check_final_checkpoint.py with split.csv, scores.csv and errors.csv.')

if __name__=='__main__':
    main()
