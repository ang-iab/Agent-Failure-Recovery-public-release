"""Sparse lexical/dense fusion and causal shortcut diagnostics."""
from __future__ import annotations
import re,time
from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import StandardScaler,normalize,OneHotEncoder
from agent_error.history_linear import fit_channels,channel_features
from agent_error.history_neural import trajectory_indices,pooled_features
from .common import ART,OLD

def role_history(u,examples,k=3):
    hist=np.zeros((len(u),1539),np.float32)
    for ids in trajectory_indices(examples):
        for t,i in enumerate(ids):
            prev=ids[max(0,t-k):t] if k is not None else ids[:t]
            if prev:
                hist[i,:1536]=u[prev,768:2304].mean(0)
                hist[i,1536:1538]=u[prev,2305:2307].mean(0)
                hist[i,1538]=1
    return hist

def role_pool(u,examples):
    # Same input width as E2 full: zero out repeated historical q and its presence.
    x=pooled_features(u,examples,None)
    d=u.shape[1];x[:,d:d+768]=0;x[:,d+2304]=0
    return x

def structural(examples):
    x=np.zeros((len(examples),8),np.float32)
    for ids in trajectory_indices(examples):
        errors=0
        for i in ids:
            e=examples[i]
            x[i]=[e['step_index'],len(e['task_text']),len(e['current_text']),len(e['observation_text']),len(e['tool_message_indices']),errors,len(e['instruction_message_indices']),len(e['history_assistant_indices'])]
            errors+=len(re.findall(r'\b(?:error|failed|failure|exception)\b',e['observation_text'],re.I))
    return np.log1p(x)

class FeatureBank:
    def __init__(self,examples,u,fit_ids,plan):
        self.examples=examples;self.u=u;self.fit_ids=fit_ids;self.plan=plan;self.maps=None;self.lex={};self.dense={};self.started=time.perf_counter()
    def lexical(self,history):
        if self.maps is None:
            path=ART/'preprocessing'/f'{self.plan}_vectorizers.joblib';path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                saved=joblib.load(path);assert saved['fit_ids']==[self.examples[i]['example_id'] for i in self.fit_ids];self.maps=saved['mappings']
            else:
                self.maps=fit_channels([self.examples[i] for i in self.fit_ids],OLD)
                joblib.dump({'mappings':self.maps,'fit_ids':[self.examples[i]['example_id'] for i in self.fit_ids]},path)
        if history not in self.lex:self.lex[history]=channel_features(self.maps,self.examples,history)
        return self.lex[history]
    def dense_features(self,history):
        if history not in self.dense:
            current_scaler=StandardScaler().fit(self.u[self.fit_ids])
            current=normalize(current_scaler.transform(self.u).astype(np.float32))
            scalers={'current':current_scaler}
            if history:
                raw_history=role_history(self.u,self.examples)
                history_scaler=StandardScaler().fit(raw_history[self.fit_ids])
                historical=normalize(history_scaler.transform(raw_history).astype(np.float32))
                # Empty memory must stay absent after centering.
                historical[raw_history[:,-1]==0]=0
                self.dense[history]=hstack([csr_matrix(current),csr_matrix(historical)],format='csr')
                scalers['history']=history_scaler
            else:self.dense[history]=csr_matrix(current)
            path=ART/'preprocessing'/f'{self.plan}_dense_{history}_v2.joblib';path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():joblib.dump({'scaler':current_scaler,'scalers':scalers,'fit_example_ids':[self.examples[i]['example_id'] for i in self.fit_ids],'history':history,'normalization':'independent training scaling and L2 norms for current/history blocks; empty history zero','version':2},path)
        return self.dense[history]
    def features(self,cfg):
        family=cfg['family'];history=cfg.get('history',False)
        if family.startswith('H'):return hstack([self.lexical(history),self.dense_features(history)*cfg['dense_weight']],format='csr')
        if family in ['L0','L1']:return self.lexical(family=='L1')
        if family in ['D0','D1']:return self.dense_features(family=='D1')
        if family in ['Qonly','AOonly']:
            self.lexical(False);fields=['task_text'] if family=='Qonly' else ['current_text','observation_text']
            return hstack([self.maps[f].transform([e[f] for e in self.examples]) for f in fields],format='csr')
        if family=='Structure':
            raw=structural(self.examples);self.struct_scaler=StandardScaler().fit(raw[self.fit_ids]);return self.struct_scaler.transform(raw)
        if family=='DomainDiagnostic':
            raw=np.array([e['domain'] for e in self.examples])[:,None];self.domain_encoder=OneHotEncoder(handle_unknown='ignore').fit(raw[self.fit_ids]);return self.domain_encoder.transform(raw)
        raise ValueError(family)
