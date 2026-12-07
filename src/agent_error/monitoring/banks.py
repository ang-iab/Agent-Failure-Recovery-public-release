"""Fixed-horizon common candidate banks. No calibration/evaluation labels loaded."""
from __future__ import annotations
import argparse, hashlib, json, time, resource
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from agent_error.io import write_json,sha256
from agent_error.history_linear import fit_channels,channel_features,fit_linear
from agent_error.history_neural import seed_everything,PreparedInputs,build_model,masked_loss,batch_size,predict_prepared
from agent_error.evidence.models import EvidenceModel
from agent_error.evidence.training import MemoryInputs,predict_w
from agent_error.evidence.runner import legacy,default_config
from .common import OUT,ART,CFG,OLD,ScopedData,event,once,sources
from .selection import summarize_candidate,choose

def spec(family,seed,rate):
    c=legacy('E3',seed) if family=='GRU' else default_config('Wh',seed=seed)
    c.update(learning_rate=rate,max_epochs=CFG[family+'_epochs'],early_stopping=False,checkpoint_every_epochs=1)
    return c

def run_bank(data,plan,family,seed,rate,device,memory=None,root=OUT,art=ART):
    bank_id=f'{plan}__{family}__seed{seed}__rate{rate:g}'
    dest=root/'banks'/bank_id;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        event(bank_id,'exact_bank_reuse',manifest_sha256=sha256(dest/'complete.json'))
        return json.loads((dest/'complete.json').read_text())
    if (dest/'started.json').exists():raise RuntimeError(f'Incomplete bank {bank_id}; record failure and use explicit new run root')
    fit,ef=data.load(plan,'fit');sel,es=data.load(plan,'selection')
    cfg=spec(family,seed,rate) if family!='L1' else {'family':'L1','C':rate,'seed':467,'epochs':1}
    stamp={'config':cfg,'source_hashes':sources(),'fit_ids':[e['example_id'] for e in ef], 'selection_ids':[e['example_id'] for e in es], 'partition_sha256':sha256(OUT/'partition_manifest.csv')}
    once(dest/'started.json',stamp);event(bank_id,'started',config=cfg)
    idhash=hashlib.sha256(json.dumps(stamp['selection_ids']).encode()).hexdigest()
    cpdir=art/'banks'/bank_id;cpdir.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter();records=[];curves=[]
    seed_everything(seed)
    if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    counts=np.bincount([e['label']+1 for e in ef],minlength=3);assert (counts>0).all()
    def save(epoch,p,bundle,loss,parameters):
        cp=cpdir/f'epoch{epoch:02d}.pt'
        if family=='L1':cp=cp.with_suffix('.joblib');joblib.dump(bundle,cp)
        else:torch.save(bundle,cp)
        pp=cpdir/f'selection_epoch{epoch:02d}.npz';np.savez_compressed(pp,ids=np.array(stamp['selection_ids']),probabilities=p)
        r=dict(candidate_id=f'{bank_id}__epoch{epoch:02d}',plan=plan,family=family,seed=seed,epoch=epoch,
            checkpoint=str(cp),checkpoint_sha256=sha256(cp),selection_probability_path=str(pp),
            selection_probability_sha256=sha256(pp),selection_ids_hash=idhash,parameters=parameters,
            **({'C':rate} if family=='L1' else {'learning_rate':rate}),**summarize_candidate(es,p))
        records.append(r);curves.append({'epoch':epoch,'weighted_loss':loss,'selection_macro_f1':r['macro_f1'],'selection_timely':r['timely'],'elapsed_seconds':time.perf_counter()-t0})
        write_json(dest/f'candidate_{epoch:02d}.json',r)
    if family=='L1':
        vector_path=art/'preprocessing'/f'{plan}.joblib';vector_path.parent.mkdir(parents=True,exist_ok=True)
        if vector_path.exists():
            saved=joblib.load(vector_path);assert saved['fit_ids']==stamp['fit_ids'];mappings=saved['mappings']
        else:
            mappings=fit_channels(ef,OLD);joblib.dump({'mappings':mappings,'fit_ids':stamp['fit_ids']},vector_path)
        x=channel_features(mappings,ef,True);xs=channel_features(mappings,es,True)
        m=fit_linear(x,np.array([e['label'] for e in ef]),rate)
        save(1,m.predict_proba(xs),{'model':m,'mappings':mappings,'family':'L1'},None,int(m.coef_.size+m.intercept_.size))
    else:
        weights=torch.tensor(len(ef)/(3*counts),dtype=torch.float32,device=device)
        if family=='GRU':
            scaler=StandardScaler().fit(data.u[fit]);train=PreparedInputs(scaler.transform(data.u[fit]),ef,cfg,device)
            selection=PreparedInputs(scaler.transform(data.u[sel]),es,cfg,device)
            m=build_model(cfg,data.u.shape[1]).to(device)
        else:
            assert memory is not None
            m=EvidenceModel('Wh',64,.2).to(device)
            y=torch.tensor([e['label']+1 for e in ef],device=device)
        opt=torch.optim.AdamW(m.parameters(),lr=rate,weight_decay=1e-4);rng=np.random.default_rng(seed)
        for epoch in range(1,cfg['max_epochs']+1):
            m.train();num=den=0.;seen=0
            if family=='GRU':batches=train.batches(rng.permutation(len(train.groups)),batch_size(cfg))
            else:
                order=rng.permutation(len(fit));batches=(order[j:j+64] for j in range(0,len(order),64))
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                if family=='GRU':
                    x,lengths,labels,_=batch;logits=m(x,lengths)
                else:
                    labels=y[batch];logits=m(*memory.batch(np.asarray(fit)[batch]))[0]
                loss=masked_loss(logits,labels,weights);assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                valid=labels!=-100;total=float(weights[labels[valid]].sum());num+=float(loss.detach())*total;den+=total;seen+=int(valid.sum())
            assert seen==len(ef)
            state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            if family=='GRU':
                p=predict_prepared(m,selection)
                bundle={'state_dict':state,'config':cfg,'input_dim':data.u.shape[1],'scaler_mean':scaler.mean_,'scaler_scale':scaler.scale_,'class_counts':counts}
            else:p=predict_w(m,memory,sel)[0];bundle={'state':state,'config':cfg,'scaler':None,'input_dim':None}
            save(epoch,p,bundle,num/den,sum(v.numel() for v in m.parameters()))
            if epoch%5==0:print(bank_id,epoch,records[-1]['macro_f1'],flush=True)
        del m,opt
    pd.DataFrame(curves).to_csv(dest/'learning_curve.csv',index=False)
    complete={'bank_id':bank_id,'candidates':records,'config':cfg,'epochs_run':len(records),'class_counts':counts.tolist(),
        'training_and_selection_seconds':time.perf_counter()-t0,'peak_gpu_bytes':torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
        'process_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'encoder_training_or_encoding_seconds':0,
        'note':'Classifier bank cost includes S inference and checkpoint serialization; cached encoder cost is recorded separately in historical encoding manifests.'}
    once(dest/'complete.json',complete);event(bank_id,'complete',seconds=complete['training_and_selection_seconds'])
    print('COMPLETE',bank_id,round(complete['training_and_selection_seconds'],1),flush=True)
    return complete

def build(device):
    assert not (OUT/'selection_manifest.json').exists(),'Selections already frozen; banks immutable'
    data=ScopedData();data.assert_partitions();memory=MemoryInputs(data.u,device)
    if not (OUT/'bank_protocol_manifest.json').exists():
        once(OUT/'bank_protocol_manifest.json',{'configuration':CFG,'source_hashes':sources(),
            'data_hashes':{s:sha256(Path(f'data/processed/{s}.jsonl')) for s in ['train','dev']},'partition_sha256':sha256(OUT/'partition_manifest.csv'),
            'initialization':'each neural rate/fold/seed freshly reset','early_stopping':False,'previous_best_only_reuse':False})
    banks=[]
    for plan in ['outer1','outer2','outer3']:
        for c in CFG['L1_C']:banks.append(run_bank(data,plan,'L1',467,c,device))
        for family in ['GRU','Wh']:
            for seed in CFG['seeds']:
                for rate in CFG[family+'_learning_rates']:banks.append(run_bank(data,plan,family,seed,rate,device,memory))
    once(OUT/'candidate_bank_manifest.json',{'banks':banks,'source_hashes':sources(),'total_candidates':sum(len(b['candidates']) for b in banks)})
    choices=[]
    for plan in ['outer1','outer2','outer3']:
        for family in CFG['families']:
            for seed in ([467] if family=='L1' else CFG['seeds']):
                candidates=[c for b in banks for c in b['candidates'] if c['plan']==plan and c['family']==family and c['seed']==seed]
                choices.append(dict(plan=plan,family=family,seed=seed,**choose(candidates)))
    once(OUT/'selection_manifest.json',{'choices':choices,'candidate_bank_sha256':sha256(OUT/'candidate_bank_manifest.json'),'configuration':CFG,'source_hashes':sources(),
         'C_E_access_before_freeze':False,'interpretation':'S scores optimized; not independent performance estimates'})
    event('selection','all_choices_frozen',choices=len(choices),changed=sum(not c['same_checkpoint'] for c in choices))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');args=p.parse_args()
    try:build(args.device)
    except Exception as e:event('banks','failed',error=repr(e));raise
