'Benchmark a small FT-Transformer on a saved corruption condition.'
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from dataLoader import PROJECT_ROOT, read_partition, verify_manifest

def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def read_one_condition(path, ids, original_y, rate, repeat, mechanism, seed):
    'Load one saved assignment and verify training-row alignment.'
    expected = round(len(ids) * rate)
    required = ['row_id','repeat','seed','corruption','original_label','corrupted_label','was_flipped']
    matches = 0
    output = None
    for block in pd.read_csv(path, compression='gzip', usecols=required,
                             dtype={'row_id':str}, keep_default_na=False,
                             chunksize=len(ids)):
        if len(block) != len(ids):
            raise ValueError('Incomplete assignment block')
        if (int(block.repeat.iloc[0]), str(block.corruption.iloc[0]), int(block.seed.iloc[0])) != (repeat,mechanism,seed):
            continue
        for col, val in [('repeat', repeat), ('seed',seed), ('corruption',mechanism)]:
            if not (block[col] == val).all():
                raise ValueError(f'Mixed {col} values in assignment block')
        if not np.array_equal(block.row_id.to_numpy(dtype=str), ids):
            raise ValueError('Frozen assignment IDs not aligned with training data')
        if not np.array_equal(block.original_label.to_numpy(dtype=np.int8), original_y):
            raise ValueError('Assignment original labels differ from train labels')
        noisy = block.corrupted_label.to_numpy(dtype=np.int8)
        flips = np.isin(block.was_flipped.astype(str).str.lower().to_numpy(), ['true','1'])
        if not np.array_equal(original_y != noisy, flips) or flips.sum() != expected:
            raise ValueError('Assignment flip mask or corruption budget mismatch')
        output = noisy.copy()
        matches += 1
    if matches != 1:
        raise ValueError(f'Expected one matching condition, found {matches}')
    return output

def make_model(n_features, width, heads, layers, dropout):
    import torch
    from torch import nn

    class TinyFTTransformer(nn.Module):
        'Simple feature-token transformer.'
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(n_features, width))
            self.bias = nn.Parameter(torch.zeros(n_features, width))
            nn.init.normal_(self.weight, std=0.02)
            self.cls = nn.Parameter(torch.zeros(1,1,width))
            layer = nn.TransformerEncoderLayer(d_model=width, nhead=heads,
                        dim_feedforward=2*width, dropout=dropout,
                        activation='gelu', batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers,
                                                 enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(width)
            self.head = nn.Linear(width,1)

        def forward(self, x):
            tok = x.unsqueeze(-1)*self.weight.unsqueeze(0)+self.bias.unsqueeze(0)
            cls = self.cls.expand(x.shape[0],-1,-1)
            hidden = self.encoder(torch.cat([cls,tok],dim=1))
            return self.head(self.final_norm(hidden[:,0])).squeeze(-1)

    return TinyFTTransformer()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=PROJECT_ROOT)
    p.add_argument('--assignments',type=Path,required=False)
    p.add_argument('--noise-rate',type=float,default=0.05)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--mechanism',choices=['random','boundary','subgroup'],default='random')
    p.add_argument('--seed',type=int,default=4371)
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--heads',type=int,default=2)
    p.add_argument('--layers',type=int,default=2)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--smoke-test',action='store_true',help='Small synthetic test, no project data needed')
    args=p.parse_args()
    if args.width%args.heads or min(args.layers,args.epochs,args.batch_size,args.threads,args.patience)<1:
        p.error('Invalid transformer configuration')
    try:
        import torch
        from torch import nn
        from torch.utils.data import TensorDataset, DataLoader
    except ImportError as exc:
        raise SystemExit('Install PyTorch: python -m pip install torch') from exc
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    start_all=time.perf_counter()
    if args.smoke_test:
        rng=np.random.default_rng(args.seed)
        x=rng.normal(size=(512,35)).astype('float32')
        labels=(x[:,0]+0.5*x[:,1]+rng.normal(size=len(x))>0).astype('int8')
        Xtrain,Xval,Xtest=x[:320],x[320:416],x[416:]
        ytrain,yval,ytest=labels[:320],labels[320:416],labels[416:]
        args.epochs=min(args.epochs,2)
    else:
        dataset='VirusTotal-Quark-K5'
        if args.assignments is None:
            p.error('--assignments is required unless --smoke-test')
        Xtrain,yclean,ids=read_partition(args.project_root,dataset,'train')
        Xval,yval,val_ids=read_partition(args.project_root,dataset,'validation')
        Xtest,ytest,test_ids=read_partition(args.project_root,dataset,'test')
        verify_manifest(args.project_root,dataset,'train',yclean,ids)
        verify_manifest(args.project_root,dataset,'validation',yval,val_ids)
        verify_manifest(args.project_root,dataset,'test',ytest,test_ids)
        ytrain=read_one_condition(args.assignments,ids,yclean,args.noise_rate,
                                  args.repeat,args.mechanism,args.seed)
        print(f'Frozen split: train={Xtrain.shape}, validation={Xval.shape}, test={Xtest.shape}',flush=True)
    scaler=StandardScaler()
    Xtrain=np.clip(scaler.fit_transform(Xtrain),-5,5).astype('float32')
    Xval=np.clip(scaler.transform(Xval),-5,5).astype('float32')
    Xtest=np.clip(scaler.transform(Xtest),-5,5).astype('float32')
    def tensor_loader(x,y,shuffle):
        return DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y.astype('float32'))),
                          batch_size=args.batch_size,shuffle=shuffle,num_workers=0)
    train_loader=tensor_loader(Xtrain,ytrain,True)
    val_loader=tensor_loader(Xval,yval,False)
    test_loader=tensor_loader(Xtest,ytest,False)
    model=make_model(Xtrain.shape[1],args.width,args.heads,args.layers,0.1)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    criterion=nn.BCEWithLogitsLoss()
    total_params=sum(p.numel() for p in model.parameters())
    print(f'Tiny FT-Transformer: {total_params:,} parameters, {Xtrain.shape[1]} feature tokens + [CLS], CPU threads={args.threads}',flush=True)
    best_auc=-1.; best_epoch=0; best_state=None; no_improve=0; times=[]
    def predict(loader):
        model.eval(); predictions=[]
        with torch.inference_mode():
            for xb,_ in loader:
                predictions.append(torch.sigmoid(model(xb)).numpy())
        return np.concatenate(predictions)
    for epoch in range(1,args.epochs+1):
        t0=time.perf_counter(); model.train(); losses=[]
        for xb,yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(xb)
            loss=criterion(logits,yb)
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        scores=predict(val_loader)
        val_auc=float(roc_auc_score(yval,scores))
        duration=time.perf_counter()-t0; times.append(duration)
        print(f'Epoch {epoch:02d}/{args.epochs}: loss={np.mean(losses):.5f}, validation_AUROC={val_auc:.6f}, {duration:.1f}s',flush=True)
        if val_auc>best_auc+1e-5:
            best_auc=val_auc;best_epoch=epoch;no_improve=0
            best_state={key:val.detach().clone() for key,val in model.state_dict().items()}
        else:
            no_improve+=1
            if no_improve>=args.patience:
                print(f'Early stop after {epoch} epochs (best at {best_epoch})',flush=True)
                break
    model.load_state_dict(best_state)
    test_probs=predict(test_loader)
    results={'dataset':'synthetic_smoke_test' if args.smoke_test else 'VirusTotal-Quark-K5',
             'noise_rate':args.noise_rate,'mechanism':args.mechanism,
             'repeat':args.repeat,'seed':args.seed,'model':'tiny_ft_transformer_feature_token',
             'features':int(Xtrain.shape[1]),'parameters':total_params,
             'width':args.width,'layers':args.layers,'heads':args.heads,
             'batch_size':args.batch_size,'threads':args.threads,
             'best_epoch':best_epoch,'epochs_run':len(times),'seconds_per_epoch':times,
             'total_seconds':time.perf_counter()-start_all,
             'validation_auroc':best_auc,'test_auroc':float(roc_auc_score(ytest,test_probs)),
             'test_ap':float(average_precision_score(ytest,test_probs))}
    print('\nBENCHMARK RESULT\n'+json.dumps(results,indent=2),flush=True)
    if not args.smoke_test:
        output_dir=args.project_root/'results'/'tiny_ft_transformer_benchmark'
        output_dir.mkdir(parents=True,exist_ok=True)
        basename=f'VirusTotal-Quark-K5_rate{args.noise_rate:.3f}_seed{args.seed}_repeat{args.repeat}_{args.mechanism}_tinyft_benchmark'
        target=output_dir/(basename+'.json')
        if target.exists():
            raise FileExistsError(f'Existing benchmark output not overwritten: {target}')
        with target.open('w',encoding='utf8') as file:
            json.dump(results,file,indent=2)
        print('Saved:',target,flush=True)

if __name__=='__main__':
    main()
