"""Deterministic small-head training, with a separate selection partition."""
from __future__ import annotations
import time,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from agent_error.history_neural import seed_everything,CurrentMLP
from agent_error.io import write_json
from .models import EvidenceModel
from .memory import ROOT
from .common import CONFIG

class MemoryInputs:
    def __init__(self,u,device):
        with np.load(ROOT/'candidates.npz') as s:self.arrays={k:s[k].copy() for k in ['ids','roles','ages','changes']}
        self.vectors=torch.from_numpy(np.load(ROOT/'vectors.npy')).to(device)
        self.qa=torch.from_numpy(u[:,:1536]).to(device);self.presence=torch.from_numpy(u[:,2304:]).to(device);self.device=device
    def batch(self,ids,override=None):
        a=self.arrays if override is None else override
        ci=torch.tensor(a['ids'][ids],device=self.device);mask=ci>=0
        chunks=self.vectors[ci.clamp(min=0)]*mask[:,:,None]
        return [self.qa[ids],chunks,torch.tensor(a['roles'][ids],device=self.device),mask,torch.tensor(a['ages'][ids],device=self.device),torch.tensor(a['changes'][ids],device=self.device),self.presence[ids]]

def predict_w(model,data,ids,override=None):
    model.eval();probs=[];gates=[]
    with torch.inference_mode():
        for j in range(0,len(ids),128):
            z,aux=model(*data.batch(ids[j:j+128],override));probs.append(z.softmax(-1).cpu().numpy());gates.extend(aux['gate'].cpu().tolist())
    return np.concatenate(probs),np.array(gates)

def fit_head(examples,fit,selection,cfg,path,checkpoint,data=None,x=None,device='cuda'):
    seed_everything(cfg['seed']);is_w=cfg['family'].startswith('W')
    if is_w:model=EvidenceModel(cfg['family'],cfg.get('hidden',64),cfg.get('dropout',.2)).to(device);scaler=None
    else:
        scaler=StandardScaler().fit(x[fit]);x=torch.tensor(scaler.transform(x).astype(np.float32),device=device)
        model=CurrentMLP(x.shape[1],cfg.get('hidden',128),cfg.get('dropout',.2)).to(device)
    labels=torch.tensor([e['label']+1 for e in examples],device=device)
    counts=np.bincount([examples[i]['label']+1 for i in fit],minlength=3);assert np.all(counts>0)
    weights=torch.tensor(len(fit)/(3*counts),dtype=torch.float32,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg.get('weight_decay',1e-4));rng=np.random.default_rng(cfg['seed'])
    def pred(ids):
        if is_w:return predict_w(model,data,ids)[0]
        model.eval()
        with torch.inference_mode():return torch.cat([model(x[ids[j:j+128]]).softmax(-1) for j in range(0,len(ids),128)]).cpu().numpy()
    curves=[];best=-1;stale=0;start=time.perf_counter();gradients={}
    for epoch in range(1,cfg.get('max_epochs',20)+1):
        model.train();num=den=0.;order=rng.permutation(fit)
        for j in range(0,len(order),cfg.get('batch_size',64)):
            ids=order[j:j+cfg.get('batch_size',64)];opt.zero_grad(set_to_none=True)
            z=model(*data.batch(ids))[0] if is_w else model(x[ids])
            loss=nn.functional.cross_entropy(z,labels[ids],weight=weights);assert torch.isfinite(loss);loss.backward()
            if not gradients:gradients={k:float(p.grad.norm()) for k,p in model.named_parameters() if p.grad is not None}
            nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total=float(weights[labels[ids]].sum());num+=float(loss.detach())*total;den+=total
        p=pred(selection);score=f1_score([examples[i]['label'] for i in selection],p.argmax(1)-1,labels=[-1,0,1],average='macro',zero_division=0)
        curves.append({'epoch':epoch,'training_weighted_loss':num/den,'selection_macro_f1':score,'elapsed_seconds':time.perf_counter()-start})
        if score>best+1e-12:best=float(score);best_epoch=epoch;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
        else:stale+=1
        if stale>=cfg.get('patience',4):break
    model.load_state_dict(state);elapsed=time.perf_counter()-start;start=time.perf_counter();p=pred(selection);inference=time.perf_counter()-start
    path.mkdir(parents=True,exist_ok=True);checkpoint.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state':state,'config':cfg,'scaler':scaler,'input_dim':None if is_w else x.shape[1]},checkpoint)
    info={'device':device,'dtype':'float32','config':cfg,'best_epoch':best_epoch,'epochs':len(curves),'selection_macro_f1':best,'trainable_parameters':sum(p.numel() for p in model.parameters()),'frozen_encoder_parameters':109486464,'class_counts':counts.tolist(),'class_weights':weights.cpu().tolist(),'training_seconds':elapsed,'selection_inference_seconds':inference,'first_batch_gradient_norms':gradients,'fit_steps':len(fit),'fit_example_ids':[examples[i]['example_id'] for i in fit],'selection_example_ids':[examples[i]['example_id'] for i in selection],'checkpoint':str(checkpoint),'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0}
    pd.DataFrame(curves).to_csv(path/'learning_curve.csv',index=False);write_json(path/'training.json',info)
    return model,scaler,info

def predict_head(checkpoint,ids,data=None,x=None,device='cuda',override=None):
    s=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=s['config']
    if cfg['family'].startswith('W'):
        m=EvidenceModel(cfg['family'],cfg.get('hidden',64),cfg.get('dropout',.2)).to(device);m.load_state_dict(s['state']);return predict_w(m,data,ids,override)
    m=CurrentMLP(s['input_dim'],cfg.get('hidden',128),cfg.get('dropout',.2)).to(device);m.load_state_dict(s['state']);m.eval()
    x=torch.tensor(s['scaler'].transform(x[ids]).astype(np.float32),device=device)
    with torch.inference_mode():p=torch.cat([m(x[j:j+128]).softmax(-1) for j in range(0,len(ids),128)]).cpu().numpy()
    return p,np.zeros(len(ids))

def sanity(data,examples,fit,device):
    rng=np.random.default_rng(467);chosen=sum([rng.choice([i for i in fit if examples[i]['label']==label],8,replace=False).tolist() for label in [-1,0,1]],[])
    seed_everything(467);m=EvidenceModel('Wg',64,0).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=0)
    y=torch.tensor([examples[i]['label']+1 for i in chosen],device=device);grad={}
    for epoch in range(250):
        m.train();opt.zero_grad();z,_=m(*data.batch(chosen));loss=nn.functional.cross_entropy(z,y);loss.backward()
        if epoch==0:grad={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.grad is not None}
        opt.step();p,_=predict_w(m,data,chosen);acc=float(np.mean(p.argmax(1)==y.cpu().numpy()))
        if acc==1:break
    assert acc==1,'Training-only attention overfit failed'
    assert all(grad[k]>0 for k in ['query.0.weight','chunk.0.weight','history_query.weight','gate.weight'])
    return {'source':'training fitting groups only','n':len(chosen),'accuracy':acc,'epochs':epoch+1,'gradients':grad,'encoder_trainable_parameters':0}
