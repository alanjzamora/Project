"""Create a reproducible 10-FP + 10-FN error sample from a final scores.csv cell.

Default cell: VirusTotal-Quark-K5 TinyFTTransformer random seed4371, aqua_filtered.
Rule (explicit and reproducible): |score - threshold| >= 0.20 -> confident_wrong_prediction;
otherwise near_threshold_wrong_prediction. Categories are descriptive, not causal.
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--scores',type=Path,required=True)
p.add_argument('--output',type=Path,default=Path('errors.csv'))
p.add_argument('--column',default='VirusTotal-Quark-K5|TinyFTTransformer|random|rate0.05|seed4371')
p.add_argument('--value',default='aqua_filtered')
p.add_argument('--seed',type=int,default=4371)
a=p.parse_args()
# Read only matching rows from a potentially large scores.csv
selected=[]
for chunk in pd.read_csv(a.scores,chunksize=200000,dtype={'row_id':str}):
    x=chunk[(chunk.column==a.column)&(chunk.value==a.value)]
    if len(x):selected.append(x)
if not selected:raise SystemExit('Target value/column missing in scores.csv')
df=pd.concat(selected,ignore_index=True)
df['prediction']=(df.score>=df.threshold).astype(int)
fp=df[(df.label==0)&(df.prediction==1)]
fn=df[(df.label==1)&(df.prediction==0)]
print('Available misclassifications:',len(fp),'FP,',len(fn),'FN')
chosen=pd.concat([fp.sample(n=min(10,len(fp)),random_state=a.seed),fn.sample(n=min(10,len(fn)),random_state=a.seed+1)],ignore_index=True)
chosen['category']=np.where(abs(chosen.score-chosen.threshold)>=0.20,'confident_wrong_prediction','near_threshold_wrong_prediction')
out=chosen[['row_id','value','column','category']]
out.to_csv(a.output,index=False)
print('Saved',len(out),'error examples to',a.output)
print('Category rule: abs(score-threshold) >= 0.20 means confident; otherwise near-threshold')
print(out.category.value_counts().to_string())
