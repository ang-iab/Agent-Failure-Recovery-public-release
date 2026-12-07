"""One pinned MPNet joint-packet 2x2; at most the last two blocks adapt."""
from __future__ import annotations
import argparse,json,time,gc,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score
from transformers import AutoModel,AutoTokenizer
from agent_error.history_neural import seed_everything
from agent_error.io import read_jsonl,write_json,sha256
from .common import ART,OUT,ENC,CONFIG,dataset,ledger_event
from .memory import ROOT

PACKET=ART/'joint_packets_v1'

def cap(ids,budget):
    return ids if len(ids)<=budget else ids[:(2*budget)//3]+ids[-(budget-(2*budget)//3):]

def build_packets():
    examples,_,_=dataset();PACKET.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(ENC['path'],local_files_only=True);meta=read_jsonl(ROOT/'candidate_provenance.jsonl')
    with np.load(ROOT/'tokens.npz') as s:flat=s['ids'];offsets=s['offsets']
    get=lambda r:flat[offsets[r['chunk_id']]:offsets[r['chunk_id']+1]].tolist()
    arrays={False:[],True:[]};records=[]
    marks={k:tok.encode('['+k+']',add_special_tokens=False) for k in ['REQUEST_POLICY','ACTION','EVIDENCE','HISTORY']}
    for ex,m in zip(examples,meta):
        assert ex['example_id']==m['example_id']
        q=tok.encode(ex['task_text'],add_special_tokens=False,truncation=False);a=tok.encode(ex['current_text'],add_special_tokens=False,truncation=False)
        obs=[r for r in m['current'] if r['role']==2][:2];hist=m['history'][:2]
        qids=cap(q,96);aids=cap(a,112)
        oids=sum([cap(get(r),104//max(1,len(obs))) for r in obs],[])
        hids=sum([cap(get(r),48//max(1,len(hist))) for r in hist],[])
        shared=marks['REQUEST_POLICY']+qids+marks['ACTION']+aids+marks['EVIDENCE']+oids
        record={'example_id':ex['example_id'],'q_original_tokens':len(q),'q_packet_tokens':len(qids),'action_original_tokens':len(a),'action_packet_tokens':len(aids),'observation_tokens':len(oids),'history_tokens':len(hids),'observation_sources':obs,'history_sources':hist,'shared_tokens_identical':True}
        for h in [False,True]:
            ids=tok.build_inputs_with_special_tokens(shared+(marks['HISTORY']+hids if h else []));assert len(ids)<=384
            arrays[h].append(ids);record['packet_length_history' if h else 'packet_length_current']=len(ids)
        records.append(record)
    for h,sequences in arrays.items():
        ids=np.full((len(examples),384),tok.pad_token_id,np.int64);mask=np.zeros_like(ids)
        for i,seq in enumerate(sequences):ids[i,:len(seq)]=seq;mask[i,:len(seq)]=1
        np.savez_compressed(PACKET/f'h{int(h)}.npz',input_ids=ids,attention_mask=mask)
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['observation_sources','history_sources']} for r in records]).to_csv(OUT/'joint_packet_lengths.csv',index=False)
    write_json(PACKET/'provenance.json',records)
    write_json(OUT/'joint_packet_manifest.json',{'version':1,'encoder':ENC,'budgets':CONFIG['joint'],'marker_tokens_additional':True,'current_shared_fields_identical':True,'head_tail_rule':'retain first floor(2*budget/3) and final remainder; no middle tokens when capped','evidence':'two selected current observation chunks, equal token allocation; two selected history chunks with separate equal allocation','n':len(examples),'action_capped':sum(r['action_original_tokens']>112 for r in records),'instructions_capped':sum(r['q_original_tokens']>96 for r in records),'source_provenance':str(PACKET/'provenance.json'),'original_test_used':False})

def inputs(history):
    with np.load(PACKET/f'h{int(history)}.npz') as s:return {k:s[k] for k in s.files}

def batch(raw,ids,device):
    n=int(raw['attention_mask'][ids].sum(1).max())
    return {k:torch.tensor(v[ids,:n],device=device) for k,v in raw.items()}

class JointModel(nn.Module):
    def __init__(self,adapt=False):
        super().__init__();self.encoder=AutoModel.from_pretrained(ENC['path'],local_files_only=True);self.encoder.requires_grad_(False);self.head=nn.Linear(768,3);self.adapt=adapt
        assert len(self.encoder.encoder.layer)==12
        if adapt:
            for block in self.encoder.encoder.layer[-2:]:block.requires_grad_(True)
    def train(self,mode=True):
        super().train(mode);self.encoder.eval()
        if mode and self.adapt:
            for block in self.encoder.encoder.layer[-2:]:block.train(True)
        return self
    def pooled(self,b):
        out=self.encoder(**b).last_hidden_state;mask=b['attention_mask'].unsqueeze(-1)
        return (out*mask).sum(1)/mask.sum(1)
    def forward(self,b):return self.head(self.pooled(b))

def encode_packets(device='cuda'):
    if not (PACKET/'h0.npz').exists():build_packets()
    seed_everything(467);m=JointModel(False).to(device).eval();m.requires_grad_(False)
    costs=[]
    for history in [False,True]:
        dest=PACKET/f'frozen_h{int(history)}.npy'
        if dest.exists():continue
        raw=inputs(history);start=time.perf_counter();vectors=[]
        with torch.inference_mode():
            for b in range(0,len(raw['input_ids']),32):vectors.append(m.pooled(batch(raw,list(range(b,min(b+32,len(raw['input_ids'])))),device)).cpu().numpy())
        np.save(dest,np.concatenate(vectors));costs.append({'history':history,'encoding_seconds':time.perf_counter()-start,'n':len(raw['input_ids']),'parameters':109486464,'trainable_encoder_parameters':0,'packet_sha256':sha256(PACKET/f'h{int(history)}.npz')})
    if costs:write_json(OUT/'joint_encoding_cost.json',costs)

def joint_predict_model(m,raw,ids,device,frozen=None):
    m.eval();probs=[]
    with torch.inference_mode():
        for b in range(0,len(ids),32):
            ix=ids[b:b+32]
            z=m.head(torch.tensor(frozen[ix],device=device)) if frozen is not None else m(batch(raw,ix,device))
            probs.append(z.softmax(-1).cpu().numpy())
    return np.concatenate(probs)

def fit_joint(examples,fit,selection,cfg,path,checkpoint,device):
    seed_everything(cfg['seed']);m=JointModel(cfg['adapt']).to(device);raw=inputs(cfg['history']);frozen=None if cfg['adapt'] else np.load(PACKET/f'frozen_h{int(cfg["history"])}.npy')
    counts=np.bincount([examples[i]['label']+1 for i in fit],minlength=3);assert (counts>0).all()
    weights=torch.tensor(len(fit)/(3*counts),dtype=torch.float32,device=device);y=torch.tensor([e['label']+1 for e in examples],device=device)
    trainable=[p for p in m.encoder.parameters() if p.requires_grad];groups=[{'params':m.head.parameters(),'lr':.001}]
    if trainable:groups.append({'params':trainable,'lr':cfg['encoder_lr']})
    opt=torch.optim.AdamW(groups,weight_decay=1e-4);rng=np.random.default_rng(cfg['seed']);best=-1;stale=0;curves=[];start=time.perf_counter();grad={}
    frozen_before=m.encoder.embeddings.word_embeddings.weight[0].detach().cpu().clone()
    for epoch in range(1,cfg.get('max_epochs',5)+1):
        m.train();num=den=0.;order=rng.permutation(fit)
        for b in range(0,len(order),16 if cfg['adapt'] else 128):
            ids=order[b:b+(16 if cfg['adapt'] else 128)];opt.zero_grad(set_to_none=True)
            logits=m(batch(raw,ids,device)) if cfg['adapt'] else m.head(torch.tensor(frozen[ids],device=device))
            loss=nn.functional.cross_entropy(logits,y[ids],weight=weights);assert torch.isfinite(loss);loss.backward()
            if not grad:grad={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.requires_grad and p.grad is not None}
            assert all(p.grad is None for p in m.encoder.embeddings.parameters())
            nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step();w=float(weights[y[ids]].sum());num+=float(loss.detach())*w;den+=w
        probs=joint_predict_model(m,raw,selection,device,frozen);score=f1_score([examples[i]['label'] for i in selection],probs.argmax(1)-1,labels=[-1,0,1],average='macro',zero_division=0)
        curves.append({'epoch':epoch,'training_weighted_loss':num/den,'selection_macro_f1':score,'elapsed_seconds':time.perf_counter()-start});print(cfg['name'],'epoch',epoch,'selection',round(score,4),flush=True)
        if score>best+1e-12:
            best=float(score);best_epoch=epoch;state={n:p.detach().cpu().clone() for n,p in m.named_parameters() if p.requires_grad};stale=0
        else:stale+=1
        if stale>=cfg.get('patience',2):break
    assert torch.equal(frozen_before,m.encoder.embeddings.word_embeddings.weight[0].detach().cpu())
    checkpoint.parent.mkdir(parents=True,exist_ok=True);torch.save({'config':cfg,'trainable_state':state,'original_revision':ENC['revision']},checkpoint)
    info={'device':device,'dtype':'float32','config':cfg,'best_epoch':best_epoch,'epochs':len(curves),'selection_macro_f1':best,'training_seconds':time.perf_counter()-start,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'trainable_encoder_parameters':sum(p.numel() for p in trainable),'total_backbone_parameters':sum(p.numel() for p in m.encoder.parameters()),'class_counts':counts.tolist(),'class_weights':weights.cpu().tolist(),'frozen_embeddings_unchanged':True,'first_batch_gradient_norms':grad,'checkpoint':str(checkpoint),'reset_from_original_revision':ENC['revision'],'fit_steps':len(fit),'packet_history':cfg['history'],'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0}
    assert info['trainable_encoder_parameters']==0 or (cfg['adapt'] and all(n.startswith(('encoder.encoder.layer.10.','encoder.encoder.layer.11.','head.')) for n in grad))
    pd.DataFrame(curves).to_csv(path/'learning_curve.csv',index=False);write_json(path/'training.json',info);del m;gc.collect();return info

def predict_joint(checkpoint,ids,device):
    s=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=s['config'];assert s['original_revision']==ENC['revision']
    m=JointModel(cfg['adapt']).to(device);missing,unexpected=m.load_state_dict(s['trainable_state'],strict=False);assert not unexpected
    assert all(name not in missing for name,p in m.named_parameters() if p.requires_grad)
    frozen=None if cfg['adapt'] else np.load(PACKET/f'frozen_h{int(cfg["history"])}.npy')
    return joint_predict_model(m,inputs(cfg['history']),ids,device,frozen)

def sanity_joint(device):
    examples,_,n=dataset();parts=json.loads((OUT/'partitions.json').read_text());rng=np.random.default_rng(467)
    chosen=sum([rng.choice([i for i in parts['screen']['fit'] if examples[i]['label']==label],3,replace=False).tolist() for label in [-1,0,1]],[])
    seed_everything(467);m=JointModel(True).to(device);raw=inputs(False);y=torch.tensor([examples[i]['label']+1 for i in chosen],device=device)
    opt=torch.optim.AdamW([{'params':[p for p in m.encoder.parameters() if p.requires_grad],'lr':1e-4},{'params':m.head.parameters(),'lr':.003}]);grad={};before=m.encoder.embeddings.word_embeddings.weight[0].detach().cpu().clone()
    for step in range(80):
        m.train();opt.zero_grad();z=m(batch(raw,chosen,device));loss=nn.functional.cross_entropy(z,y);loss.backward()
        if not grad:grad={name:float(p.grad.norm()) for name,p in m.named_parameters() if p.requires_grad and p.grad is not None}
        assert all(p.grad is None for p in m.encoder.encoder.layer[0].parameters());opt.step();p=joint_predict_model(m,raw,chosen,device);acc=float(np.mean(p.argmax(1)==y.cpu().numpy()))
        if acc==1:break
    assert acc==1 and torch.equal(before,m.encoder.embeddings.word_embeddings.weight[0].detach().cpu())
    assert any('layer.10.' in name and v>0 for name,v in grad.items()) and any('layer.11.' in name and v>0 for name,v in grad.items())
    write_json(OUT/'joint_sanity.json',{'source':'training fitting groups only','n':len(chosen),'training_accuracy':acc,'steps':step+1,'gradient_norms':grad,'frozen_earlier_parameters_have_no_gradients':True,'frozen_embedding_unchanged':True,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['packets','encode','sanity']);p.add_argument('--device',default='cuda');a=p.parse_args()
    if a.command=='packets':build_packets()
    elif a.command=='encode':encode_packets(a.device)
    else:sanity_joint(a.device)
