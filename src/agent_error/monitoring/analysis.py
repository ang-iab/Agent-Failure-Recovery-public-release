"""Seed-specific OOF pooling and paired complete-component contrasts."""
from __future__ import annotations
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from agent_error.io import write_json
from agent_error.evaluation import evaluate_by_domain
from agent_error.episodes.uncertainty import seed_summary
from .common import OUT,CFG,event
from .evaluate import META,monitored

RATES={'timely':('episodes_detected_within_1','episodes'),
    'episode_detection':('detected_episodes','episodes'),'onset':('onset_flags','episodes'),
    'clean_far':('clean_false_alarm_trajectories','clean_trajectories'),
    'exit_far':('exit_false_flags','observed_exits'),
    'nonincorrect_burden':('nonincorrect_step_flags','nonincorrect_steps')}
NAMES=['macro_f1']+list(RATES)

def statistics(frame,target):
    groups=sorted(frame.leakage_group_id.unique());rows=[]
    for g in groups:
        f=frame[frame.leakage_group_id==g];ex=f[META].to_dict('records');p=f[['prob_-1','prob_0','prob_1']].to_numpy()
        counts=monitored(ex,p,f[f'threshold_{target:g}'].to_numpy())['counts']
        cm=confusion_matrix(f.label,f.prediction,labels=[-1,0,1]).ravel().tolist()
        rows.append(cm+[counts[k] for pair in RATES.values() for k in pair])
    return groups,np.asarray(rows,float)

def values(s):
    cm=s[...,:9].reshape(*s.shape[:-1],3,3);den=cm.sum(-1)+cm.sum(-2);tp=np.diagonal(cm,axis1=-2,axis2=-1)
    f1=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0).mean(-1)
    pairs=s[...,9:].reshape(*s.shape[:-1],len(RATES),2)
    rates=np.divide(pairs[...,0],pairs[...,1],out=np.full(pairs.shape[:-1],np.nan),where=pairs[...,1]>0)
    return np.concatenate([f1[...,None],rates],-1)

def bootstrap(left,right,groups,replicates=2000,seed=947):
    assert left.shape==right.shape and left.shape[0]==len(set(groups))
    point=(values(right.sum(0))-values(left.sum(0))).mean(0)
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(replicates):
        ids=rng.integers(len(groups),size=len(groups))
        draws.append((values(right[ids].sum(0))-values(left[ids].sum(0))).mean(0))
    draws=np.asarray(draws)
    return {'groups':len(groups),'seeds':left.shape[1],'replicates':replicates,'seed':seed,
        'metrics':{k:{'difference':float(point[i]),'ci95':np.nanquantile(draws[:,i],[.025,.975]).tolist()} for i,k in enumerate(NAMES)},
        'joint_bootstrap_fraction_detection_and_far_increase':float(np.mean((draws[:,1]>0)&(draws[:,4]>0))),
        'note':'Same whole-component draws across selectors and seeds; average metric differences, never probabilities; conditional on fitted models and reused data.'}

def analyze():
    manifest=json.loads((OUT/'selection_manifest.json').read_text());complete=json.loads((OUT/'outer_complete.json').read_text());cal=json.loads((OUT/'calibration_manifest.json').read_text())
    frames={};fold=[];diagnostics=[]
    for choice in manifest['choices']:
        for selector in ['F','M']:
            c=choice[selector];cid=c['candidate_id'];f=pd.read_csv(complete['predictions'][cid],float_precision='round_trip')
            frames.setdefault((c['family'],selector,c['seed']),[]).append(f)
            metrics=json.loads((OUT/'selected'/cid/'metrics.json').read_text());cls=metrics['classification']['all']
            for alpha in CFG['calibration_targets']:
                m=metrics['monitoring'][str(alpha)];r=m['rates'];row=dict(family=c['family'],selector=selector,seed=c['seed'],plan=c['plan'],target=alpha,macro_f1=cls['macro_f1'],accuracy=cls['accuracy'],**r)
                fold.append(row)
                diagnostics.append(dict(row,candidate_id=cid,epoch=c['epoch'],learning_rate=c.get('learning_rate'),C=c.get('C'),
                    selection_macro_f1=c['macro_f1'],selection_timely=c['timely'],selection_threshold=c['provisional_calibration']['threshold'],
                    selection_far=c['provisional_calibration']['calibration_far'],selection_n_clean=c['provisional_calibration']['n_clean'],
                    final_calibration_threshold=cal['items'][cid]['thresholds'][str(alpha)]['threshold'],same_checkpoint=choice['same_checkpoint']))
    pooled={};rows=[];metricsroot=OUT/'pooled';metricsroot.mkdir(exist_ok=True)
    for key,fs in frames.items():
        f=pd.concat(fs,ignore_index=True).sort_values(['trajectory_id','step_index']).reset_index(drop=True)
        assert not f.example_id.duplicated().any() and len(f)==5959
        pooled[key]=f;family,selector,seed=key;ex=f[META].to_dict('records');p=f[['prob_-1','prob_0','prob_1']].to_numpy()
        cls=evaluate_by_domain(ex,f.prediction.to_numpy());f.to_csv(metricsroot/f'{family}_{selector}_seed{seed}_predictions.csv',index=False)
        ms={}
        for a in CFG['calibration_targets']:
            m=monitored(ex,p,f[f'threshold_{a:g}'].to_numpy());ms[str(a)]=m
            rows.append(dict(family=family,selector=selector,seed=seed,target=a,macro_f1=cls['all']['macro_f1'],accuracy=cls['all']['accuracy'],
                incorrect_f1=cls['all']['per_class']['-1']['f1'],neutral_f1=cls['all']['per_class']['0']['f1'],
                argmax_first_error=cls['all']['first_error_accuracy_errors_only'],**m['rates'],
                detected_only_delay=m['detected_only_delay']['mean'],missed_episodes=m['counts']['missed_episodes']))
        write_json(metricsroot/f'{family}_{selector}_seed{seed}_metrics.json',{'classification':cls,'monitoring':ms})
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'pooled_seed_metrics.csv',index=False)
    columns=[k for k in frame if k not in ['family','selector','seed','target']]
    seed_summary(frame,['family','selector','target'],columns).to_csv(OUT/'pooled_summary.csv',index=False)
    pd.DataFrame(fold).to_csv(OUT/'fold_metrics.csv',index=False);pd.DataFrame(diagnostics).to_csv(OUT/'selection_diagnostics.csv',index=False)
    pd.DataFrame(fold).groupby(['family','selector','seed','target']).macro_f1.agg(['mean','std']).to_csv(OUT/'fold_mean_f1.csv')
    contrasts=[]
    for family in CFG['families']:
        for a in CFG['calibration_targets']:
            arrays={s:[] for s in ['F','M']}
            for seed in ([467] if family=='L1' else CFG['seeds']):
                for sel in ['F','M']:
                    groups,stats=statistics(pooled[(family,sel,seed)],a);arrays[sel].append(stats)
            r=bootstrap(np.stack(arrays['F'],1),np.stack(arrays['M'],1),groups,CFG['bootstrap_replicates'],CFG['bootstrap_seed'])
            contrasts.append(dict(family=family,target=a,contrast='M minus F',**r))
    write_json(OUT/'paired_intervals.json',contrasts)
    event('analysis','complete',changed=sum(not c['same_checkpoint'] for c in manifest['choices']),choices=len(manifest['choices']))

if __name__=='__main__':analyze()
