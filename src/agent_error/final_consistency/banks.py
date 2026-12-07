"""Fixed 20-epoch fitting/S banks; never opens calibration or outer labels."""
from __future__ import annotations
import argparse,hashlib,json,resource,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from agent_error.history_neural import seed_everything,masked_loss
from agent_error.io import sha256
from agent_error.evidence.training import MemoryInputs
from .common import OUT,ART,ScopedData,event,once,source_hashes
from .models import ComparisonWh,FeatureInputs,predict

CFG=json.loads(Path('configs/final_consistency/protocol.json').read_text())

def run_bank(data,plan,family,seed,rate,memory=None,root=OUT,art=ART):
    bank_id=f'{plan}__{family}__seed{seed}__rate{rate:g}';dest=root/'banks'/bank_id
    if (dest/'complete.json').exists():return json.loads((dest/'complete.json').read_text())
    if (dest/'started.json').exists():raise RuntimeError(f'Incomplete bank: {dest}; preserve and diagnose before retry')
    fit,ef=data.load(plan,'fit');sel,es=data.load(plan,'selection')
    cfg={'family':family,'seed':seed,'learning_rate':rate,'hidden':64,'dropout':.2,'epochs':20,
         'batch_size':64,'weight_decay':1e-4,'gradient_clip':1.,'early_stopping':False,'device':'cpu','threads':2}
    stamp={'config':cfg,'fit_ids':[e['example_id'] for e in ef],'selection_ids':[e['example_id'] for e in es],
           'source_hashes':source_hashes(),'feature_manifest_sha256':sha256(OUT/'feature_manifest.json'),
           'partition_sha256':sha256(OUT/'partition_manifest.csv')}
    once(dest/'started.json',stamp);event(bank_id,'started',config=cfg)
    seed_everything(seed);torch.set_num_threads(2)
    model=ComparisonWh(family);inputs=FeatureInputs(data.u,fit,family,memory=memory)
    labels=torch.tensor([e['label']+1 for e in ef]);counts=np.bincount(labels,minlength=3);assert (counts>0).all()
    weights=torch.tensor(len(fit)/(3*counts),dtype=torch.float32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=1e-4);rng=np.random.default_rng(seed)
    cpdir=art/'banks'/bank_id;cpdir.mkdir(parents=True,exist_ok=True);curves=[];records=[];t0=time.perf_counter();grad={}
    for epoch in range(1,21):
        model.train();numerator=denominator=0.;seen=0;order=rng.permutation(len(fit))
        for j in range(0,len(order),64):
            local=order[j:j+64];ix=np.asarray(fit)[local];optimizer.zero_grad(set_to_none=True)
            logits,_=model(*inputs.batch(ix));loss=masked_loss(logits,labels[local],weights);assert torch.isfinite(loss)
            loss.backward()
            if not grad:grad={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.grad is not None}
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total=float(weights[labels[local]].sum());numerator+=float(loss.detach())*total;denominator+=total;seen+=len(local)
        assert seen==len(fit)
        p=predict(model,inputs,sel);score=float(f1_score([e['label'] for e in es],p.argmax(1)-1,labels=[-1,0,1],average='macro',zero_division=0))
        cp=cpdir/f'epoch{epoch:02d}.pt';torch.save({'state':model.state_dict(),'config':cfg,'scalers':inputs.scalers,
            'fit_indices':fit,'feature_manifest_sha256':stamp['feature_manifest_sha256']},cp)
        pp=cpdir/f'selection_epoch{epoch:02d}.npz';np.savez_compressed(pp,ids=np.array(stamp['selection_ids']),probabilities=p)
        record={'candidate_id':f'{bank_id}__epoch{epoch:02d}','plan':plan,'family':family,'seed':seed,'learning_rate':rate,
            'epoch':epoch,'macro_f1':score,'checkpoint':str(cp),'checkpoint_sha256':sha256(cp),
            'selection_probability_path':str(pp),'selection_probability_sha256':sha256(pp),
            'selection_ids_hash':hashlib.sha256(json.dumps(stamp['selection_ids']).encode()).hexdigest(),
            'parameters':sum(v.numel() for v in model.parameters())}
        records.append(record);curves.append({'epoch':epoch,'weighted_loss':numerator/denominator,'selection_macro_f1':score,'elapsed_seconds':time.perf_counter()-t0})
        once(dest/f'candidate_{epoch:02d}.json',record)
    pd.DataFrame(curves).to_csv(dest/'learning_curve.csv',index=False)
    done={'bank_id':bank_id,'config':cfg,'candidates':records,'epochs_run':20,'class_counts':counts.tolist(),
        'class_weights':weights.tolist(),'first_batch_gradients':grad,'training_and_selection_seconds':time.perf_counter()-t0,
        'process_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'new_encoder_seconds':0,
        'cost_note':'CPU classifier fitting plus S inference and serialization; historical frozen encoding cost separate'}
    once(dest/'complete.json',done);event(bank_id,'complete',seconds=done['training_and_selection_seconds'])
    print('COMPLETE',bank_id,round(done['training_and_selection_seconds'],1),max(r['macro_f1'] for r in records),flush=True)
    return done

def sanity():
    data=ScopedData();fit,ef=data.load('screen','fit');rng=np.random.default_rng(467)
    local=sum([rng.choice([i for i,e in enumerate(ef) if e['label']==c],8,replace=False).tolist() for c in [-1,0,1]],[])
    selected=[fit[i] for i in local];seed_everything(467);torch.set_num_threads(2)
    inputs=FeatureInputs(data.u,selected,'Wh_both');model=ComparisonWh('Wh_both',dropout=0.)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0);y=torch.tensor([ef[i]['label']+1 for i in local]);t0=time.perf_counter()
    for epoch in range(250):
        optimizer.zero_grad();z=model(*inputs.batch(selected))[0];loss=torch.nn.functional.cross_entropy(z,y);loss.backward();optimizer.step()
        p=predict(model,inputs,selected);accuracy=float((p.argmax(1)==y.numpy()).mean())
        if accuracy==1.:break
    assert accuracy==1.,'F-only overfit check failed'
    once(OUT/'sanity.json',{'fit_example_ids':[ef[i]['example_id'] for i in local],'accuracy':accuracy,'iterations':epoch+1,
         'seconds':time.perf_counter()-t0,'encoder_loaded_or_trainable':False,'benchmark_result':False})
    print('Training-only sanity passed',epoch+1,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',choices=['screen','outer1','outer2','outer3']);p.add_argument('--family');p.add_argument('--seed',type=int,default=467);p.add_argument('--rate',type=float);p.add_argument('--sanity',action='store_true');a=p.parse_args()
    if a.sanity:sanity();return
    assert not (OUT/'selection_manifest.json').exists(),'No new banks after selection freeze'
    assert (OUT/'protocol_freeze.json').exists(),'Freeze protocol before fitting'
    data=ScopedData();data.validate();run_bank(data,a.plan,a.family,a.seed,a.rate)

if __name__=='__main__':
    try:main()
    except Exception as e:event('bank_command','failed',error=repr(e));raise
