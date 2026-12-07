"""Post-core grouped data-size diagnostic; full original training, no test or alarms."""
from __future__ import annotations
import argparse,json,time
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
from agent_error.io import write_json
from agent_error.evaluation import evaluate
from agent_error.history_linear import fit_linear
from .common import OUT,ART,dataset,ledger_event
from .features import FeatureBank
from .training import MemoryInputs,fit_head,predict_head


def run(device):
    assert (OUT/'report_validation.json').exists(),'Learning curves wait for a verified core report'
    manifest=json.loads((OUT/'frozen_shortlist.json').read_text())
    assert len(list((OUT/'runs').glob('outer*/complete.json')))==21
    assert len(list((OUT/'runs').glob('transfer_*/complete.json')))==20
    examples,u,n=dataset();dev=list(range(n,len(examples)));bygroup=defaultdict(list)
    for i,e in enumerate(examples[:n]):bygroup[e['leakage_group_id']].append(i)
    strata=defaultdict(list)
    for g,ids in bygroup.items():strata[tuple(sorted({examples[i]['domain'] for i in ids}))].append(g)
    wc=next(c for c in manifest['new_shortlist'] if c['family'].startswith('W'));memory=MemoryInputs(u,device);rows=[];completed={}
    for subsample_seed in [947,948]:
        rng=np.random.default_rng(subsample_seed);orders={d:rng.permutation(sorted(gs)).tolist() for d,gs in sorted(strata.items())}
        for fraction in [.25,.5,1.]:
            groups=sorted(g for d,gs in orders.items() for g in gs[:max(1,round(len(gs)*fraction))]);fit=sorted(i for g in groups for i in bygroup[g]);key=tuple(groups)
            for family in ['L1',wc['family']]:
                name=f'curve_{family}_fraction{fraction:g}_groups{subsample_seed}';path=OUT/'learning_curves'/name;path.mkdir(parents=True,exist_ok=True)
                if (family,key) in completed:
                    row=dict(completed[(family,key)],subsampling_seed=subsample_seed,run_id=name,reuses_identical_group_fit=completed[(family,key)]['run_id']);rows.append(row);write_json(path/'complete.json',row);continue
                if (path/'complete.json').exists():row=json.loads((path/'complete.json').read_text());completed[(family,key)]=row;rows.append(row);continue
                ledger_event(name,'running',fraction=fraction,subsampling_seed=subsample_seed,training_seed=467,groups=groups)
                t=time.perf_counter()
                if family=='L1':
                    bank=FeatureBank(examples,u,fit,name);x=bank.lexical(True);model=fit_linear(x[fit],np.array([examples[i]['label'] for i in fit]),1.,467);probs=model.predict_proba(x[dev]);params=int(model.coef_.size+model.intercept_.size);best=None
                    ckpt=ART/'models'/f'{name}.joblib';joblib.dump({'model':model,'groups':groups,'preprocessing_plan':name},ckpt)
                else:
                    ckpt=ART/'models'/f'{name}.pt';model,_,info=fit_head(examples,fit,dev,wc,path,ckpt,data=memory,device=device);del model
                    probs,_=predict_head(ckpt,dev,data=memory,device=device);params=info['trainable_parameters'];best=info['best_epoch']
                metric=evaluate(examples[n:],probs.argmax(1)-1);row={'run_id':name,'family':family,'fraction':fraction,'subsampling_seed':subsample_seed,'training_seed':467,'groups':len(groups),'steps':len(fit),'dev_macro_f1':metric['macro_f1'],'dev_accuracy':metric['accuracy'],'parameters':params,'best_epoch':best,'seconds':time.perf_counter()-t,'group_ids':groups,'reuses_identical_group_fit':None,'note':'Fractions of all 129 original training components, with unchanged dev selection; no threshold/operational comparison to calibration-reserved screen.'}
                pd.DataFrame({'example_id':[examples[i]['example_id'] for i in dev],'prediction':probs.argmax(1)-1,'prob_-1':probs[:,0],'prob_0':probs[:,1],'prob_1':probs[:,2]}).to_csv(path/'dev_predictions.csv',index=False)
                write_json(path/'metrics.json',metric);write_json(path/'complete.json',row);ledger_event(name,'complete',macro_f1=row['dev_macro_f1']);completed[(family,key)]=row;rows.append(row);print(name,row['dev_macro_f1'],flush=True)
    pd.DataFrame([{k:v for k,v in r.items() if k!='group_ids'} for r in rows]).to_csv(OUT/'grouped_learning_curves.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');a=p.parse_args();run(a.device)
