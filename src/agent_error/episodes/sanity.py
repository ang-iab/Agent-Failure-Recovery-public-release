"""Overfit real fitting-only targets; retain their complete causal GRU prefixes."""
import argparse
import numpy as np
import torch
from agent_error.history_neural import seed_everything, trajectory_indices
from agent_error.io import write_json
from .common import OUT, event
from .runs import Experiment
from .continuation import extension_config
from .training import load_features, fit_scaler, Inputs, predict
from .models import ExtendedDetector, transition_targets, objective_loss

def run(device):
    exp=Experiment(device);fit=exp.parts['screen']['fit'];ex=exp.ex;u=exp.u
    rng=np.random.default_rng(467);groups=trajectory_indices([ex[i] for i in fit]);local=[]
    for j in rng.permutation(len(groups)):
        local.extend(groups[j])
        if min(np.bincount([ex[fit[i]]['label']+1 for i in local],minlength=3))>=8:break
    ids=[fit[i] for i in sorted(local)];chosen=[]
    for y in [-1,0,1]:chosen.extend(rng.choice([j for j,i in enumerate(ids) if ex[i]['label']==y],8,replace=False).tolist())
    features=load_features(ex,'relations');results={}
    for family in ['E3','Wg']:
        seed_everything(467);cfg=extension_config(family,features='relations',objective='T1',weight=.1);cfg['dropout']=0.
        cfg['batch_trajectories']=len(groups);cfg['batch_size']=len(ids)
        data=Inputs(ex,u,ids,cfg,device,exp.mem(),fit_scaler(u,ids) if family=='E3' else None,features,fit_scaler(features,ids))
        model=ExtendedDetector(cfg).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0.)
        labels=torch.full((len(ids),),-100,device=device);labels[chosen]=torch.tensor([ex[ids[j]]['label']+1 for j in chosen],device=device)
        targets=transition_targets([ex[i] for i in ids]).to(device);gradient={}
        for epoch in range(250):
            model.train()
            for inputs,feat,mapping in data.batches(np.arange(len(data.groups))):
                valid=mapping>=0;y=torch.full(mapping.shape,-100,device=device);t=y.clone()
                y[valid]=labels[mapping[valid]];t[valid]=targets[mapping[valid]]
                opt.zero_grad();z,tz,_=model(*inputs,features=feat)
                loss,_=objective_loss(z,y,t,torch.ones(3,device=device),aux_logits=tz,transition_weights=torch.ones(4,device=device),auxiliary_weight=.1)
                loss.backward()
                if epoch==0:gradient={k:float(p.grad.norm()) for k,p in model.named_parameters() if p.grad is not None}
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            p,_=predict(model,data);accuracy=float(np.mean(p[chosen].argmax(1)==labels[chosen].cpu().numpy()))
            if accuracy==1.:break
        assert accuracy==1.,f'{family} failed training-only overfit'
        names=['feature_projection.0.weight','transition_head.weight']+(['base.gru.weight_hh_l0'] if family=='E3' else ['base.gate.weight','base.history_query.weight'])
        assert all(gradient[k]>0 for k in names)
        results[family]={'accuracy':accuracy,'epochs':epoch+1,'supervised_steps':len(chosen),'prefix_steps':len(ids),'first_gradient_norms':gradient}
    result={'source':'screen fitting groups only; 8 real targets per class with full causal prefixes',
        'fit_group_ids':sorted({ex[i]['leakage_group_id'] for i in ids}),'supervised_example_ids':[ex[ids[j]]['example_id'] for j in chosen],
        'models':results,'encoder_trainable_parameters':0,'original_test_used':False}
    write_json(OUT/'extension_sanity.json',result);event('extension_sanity','passed',models={k:v['accuracy'] for k,v in results.items()});print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');run(p.parse_args().device)
