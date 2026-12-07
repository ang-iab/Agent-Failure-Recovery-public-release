"""A separately ablatable, availability-masked nonlinear correction to Wh."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from agent_error.evidence.models import EvidenceModel
from agent_error.evidence.training import MemoryInputs
from .common import OUT

FAMILIES=('Wh','Wh_schema','Wh_revision','Wh_both','Wh_counts','Wh_capacity')

class ComparisonWh(nn.Module):
    def __init__(self,family:str,hidden:int=64,dropout:float=.2):
        super().__init__();assert family in FAMILIES;self.family=family
        self.backbone=EvidenceModel('Wh',64,dropout)
        self.has_schema=family in ('Wh_schema','Wh_both','Wh_counts','Wh_capacity')
        self.has_revision=family in ('Wh_revision','Wh_both','Wh_counts','Wh_capacity')
        # Preserve backbone initialization and its subsequent dropout RNG stream.
        # Additional layers receive deterministic weights without consuming that stream.
        with torch.random.fork_rng(devices=[]):
            if self.has_schema:self.schema_head=nn.Sequential(nn.Linear(8,hidden),nn.ReLU(),nn.Linear(hidden,3))
            if self.has_revision:
                self.project=nn.Sequential(nn.Linear(1536,hidden),nn.ReLU())
                self.revision_head=nn.Sequential(nn.Linear(4*hidden+12,hidden),nn.ReLU(),nn.Linear(hidden,3))

    def forward(self,*args):
        memory=args[:7];schema,current,previous,metadata,available=args[7:]
        logits,aux=self.backbone(*memory);correction=torch.zeros_like(logits)
        if self.has_schema:correction=correction+self.schema_head(schema)*available[:,0,None]
        if self.has_revision:
            c=self.project(current);p=self.project(previous)
            joined=torch.cat([c,p,c-p,c*p,metadata],-1)
            correction=correction+self.revision_head(joined)*available[:,1,None]
        return logits+correction,{**aux,'comparison_correction':correction}

class FeatureInputs:
    """Frozen vectors; normalization is fitted only to this run's fitting indices."""
    def __init__(self,u:np.ndarray,fit:list[int],family:str,scalers=None,memory=None):
        self.family=family;self.memory=memory or MemoryInputs(u,'cpu')
        manifest=json.loads((OUT/'feature_manifest.json').read_text())
        with np.load(Path(manifest['root'])/'features.npz') as z:
            raw={k:z[k].copy() for k in ['schema','control_schema','revision_meta','previous','availability']}
        controls=family in ('Wh_counts','Wh_capacity')
        s=raw['control_schema'] if controls else raw['schema'];m=raw['revision_meta']
        if controls:m[:,10:]=0 # no argument-change or key-difference relation
        self.scalers=scalers or {'schema':StandardScaler().fit(s[fit]),'metadata':StandardScaler().fit(m[fit])}
        self.schema=torch.from_numpy(self.scalers['schema'].transform(s).astype(np.float32))
        self.metadata=torch.from_numpy(self.scalers['metadata'].transform(m).astype(np.float32))
        self.current=torch.from_numpy(u[:,768:2304].copy())
        self.previous=torch.from_numpy(u[raw['previous'].clip(min=0),768:2304].copy())
        self.available=torch.from_numpy(raw['availability'].astype(np.float32))
        self.previous[raw['previous']<0]=0
        if family=='Wh_counts':self.current.zero_();self.previous.zero_()
        elif family=='Wh_capacity':self.previous=self.current
        self.fit_indices=list(fit)

    def batch(self,ids):
        return self.memory.batch(ids)+[self.schema[ids],self.current[ids],self.previous[ids],self.metadata[ids],self.available[ids]]

def predict(model,inputs,ids,batch_size=128):
    model.eval();out=[]
    with torch.inference_mode():
        for j in range(0,len(ids),batch_size):out.append(model(*inputs.batch(ids[j:j+batch_size]))[0].softmax(-1).numpy())
    return np.concatenate(out)
