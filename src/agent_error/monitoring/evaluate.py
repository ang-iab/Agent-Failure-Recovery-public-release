"""Two explicit freezes: all selections, then all C thresholds, then E once."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from agent_error.io import sha256,write_json
from agent_error.history_linear import linear_predict
from agent_error.history_neural import predict_checkpoint
from agent_error.evidence.training import MemoryInputs,predict_head
from agent_error.evaluation import evaluate_by_domain
from agent_error.history_analysis import transitions
from agent_error.episodes.metrics import episode_metrics
from .common import OUT,ART,CFG,ScopedData,event,once
from .selection import threshold
from .calibration import stability

META=['example_id','trajectory_id','leakage_group_id','domain','step_index','message_index','label']

def selected():
    manifest=json.loads((OUT/'selection_manifest.json').read_text());unique={}
    for c in manifest['choices']:
        for selector in ['F','M']:
            r=c[selector];assert sha256(Path(r['checkpoint']))==r['checkpoint_sha256']
            unique[r['candidate_id']]=r
    return manifest,unique

def prediction(data,c,part,memory,device):
    ids,ex=data.load(c['plan'],part)
    path=ART/'selected'/c['candidate_id']/f'{part}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        z=np.load(path);assert z['ids'].tolist()==[e['example_id'] for e in ex]
        return ex,z['probabilities'].copy(),0.,True
    started=time.perf_counter();checkpoint=Path(c['checkpoint'])
    if c['family']=='L1':p=linear_predict(joblib.load(checkpoint),ex,None)
    elif c['family']=='GRU':p=predict_checkpoint(checkpoint,data.u[ids],ex,device)
    else:p=predict_head(checkpoint,ids,data=memory,device=device)[0]
    elapsed=time.perf_counter()-started
    np.savez_compressed(path,ids=np.array([e['example_id'] for e in ex]),probabilities=p)
    event(c['candidate_id'],'inference',partition=part,seconds=elapsed,steps=len(ex),prediction_sha256=sha256(path))
    return ex,p,elapsed,False

def monitored(ex,p,thresholds):
    m=episode_metrics(ex,p[:,0],thresholds);flags=p[:,0]>thresholds;nonincorrect=np.array([e['label']!=-1 for e in ex])
    m['counts'].update(nonincorrect_steps=int(nonincorrect.sum()),nonincorrect_step_flags=int((nonincorrect&flags).sum()),
        alarm_steps=int(flags.sum()),threshold_tied_steps=int((p[:,0]==thresholds).sum()),
        clean_components=len({r['group'] for r in m['trajectory_records'] if r['clean']}))
    m['rates']['nonincorrect_step_flag_rate']=float(flags[nonincorrect].mean()) if nonincorrect.any() else None
    m['no_alarm_degenerate']=not bool(flags.any())
    m['episode_length_quantiles']=np.quantile([r['length'] for r in m['episodes']],[0,.25,.5,.75,1]).tolist() if m['episodes'] else None
    return m

def calibrate_all(device):
    assert not (OUT/'calibration_manifest.json').exists(),'Thresholds already frozen'
    manifest,unique=selected();data=ScopedData();memory=MemoryInputs(data.u,device);items={}
    for cid,c in unique.items():
        ex,p,seconds,reused=prediction(data,c,'calibration',memory,device)
        items[cid]={'checkpoint_sha256':c['checkpoint_sha256'],'calibration_ids':[e['example_id'] for e in ex],
            'calibration_components':sorted({e['leakage_group_id'] for e in ex}),
            'thresholds':{str(a):threshold(ex,p[:,0],a) for a in CFG['calibration_targets']},'seconds':seconds,'inference_reused':reused}
    once(OUT/'calibration_manifest.json',{'selection_manifest_sha256':sha256(OUT/'selection_manifest.json'),'items':items,'threshold_rule':'strict probability > threshold; conservative clean-trajectory maxima'})
    event('calibration','all_thresholds_frozen',unique_checkpoints=len(items))

def outer(device):
    assert not (OUT/'outer_complete.json').exists(),'Outer evaluation already completed; use stored predictions for predefined analysis'
    manifest,unique=selected();cal=json.loads((OUT/'calibration_manifest.json').read_text())
    assert cal['selection_manifest_sha256']==sha256(OUT/'selection_manifest.json')
    data=ScopedData();memory=MemoryInputs(data.u,device);paths={}
    for cid,c in unique.items():
        ex,p,seconds,reused=prediction(data,c,'evaluation',memory,device)
        f=pd.DataFrame([{k:e[k] for k in META} for e in ex]);f['prediction']=p.argmax(1)-1
        for j,label in enumerate([-1,0,1]):f[f'prob_{label}']=p[:,j].astype(np.float64)
        f['plan']=c['plan'];f['seed']=c['seed'];f['candidate_id']=cid
        ms={}
        for alpha in CFG['calibration_targets']:
            tau=cal['items'][cid]['thresholds'][str(alpha)]['threshold']
            if tau is None:ms[str(alpha)]={'unavailable':True};continue
            f[f'threshold_{alpha:g}']=tau;ms[str(alpha)]=monitored(ex,p,tau)
        dest=OUT/'selected'/cid;dest.mkdir(parents=True,exist_ok=True)
        f.to_csv(dest/'evaluation_predictions.csv',index=False)
        write_json(dest/'metrics.json',{'classification':evaluate_by_domain(ex,p.argmax(1)-1),
            'argmax_transitions':transitions(ex,p.argmax(1)-1),'monitoring':ms,'inference_seconds':seconds,'inference_reused':reused})
        paths[cid]=str(dest/'evaluation_predictions.csv')
    once(OUT/'outer_complete.json',{'predictions':paths,'selection_sha256':sha256(OUT/'selection_manifest.json'),
        'calibration_sha256':sha256(OUT/'calibration_manifest.json'),'unique_evaluation_inferences':len(paths),'note':'One E inference per distinct selected checkpoint; same-choice selectors share exactly'})
    event('outer','complete',unique_checkpoints=len(paths))

def diagnostics():
    _,unique=selected();data=ScopedData();summaries=[]
    for cid,c in unique.items():
        dest=OUT/'stability'/cid;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'complete.json').exists():continue
        _,ex=data.load(c['plan'],'calibration');z=np.load(ART/'selected'/cid/'calibration.npz')
        assert z['ids'].tolist()==[e['example_id'] for e in ex]
        rows=[]
        for alpha in CFG['calibration_targets']:
            r=stability(ex,z['probabilities'][:,0],alpha,CFG['calibration_bootstrap_replicates'],CFG['bootstrap_seed'])
            write_json(dest/f'target_{alpha:g}.json',r)
            rows.append({'candidate_id':cid,'target':alpha,**r['main_calibration_unchanged'],
                **(r['bootstrap_threshold_quantiles'] or {}),'undefined_draws':r['undefined_bootstrap_draws'],
                'loco_far':r['loco_rates']['clean_trajectory_far'],'loco_timely':r['loco_rates']['episode_detection_within_1'],
                'loco_threshold_min':min(x['calibration']['threshold'] for x in r['loco'] if x['calibration']['threshold'] is not None),
                'loco_threshold_max':max(x['calibration']['threshold'] for x in r['loco'] if x['calibration']['threshold'] is not None)})
        once(dest/'complete.json',rows);print('stability',cid,flush=True)
    for path in (OUT/'stability').glob('*/complete.json'):summaries.extend(json.loads(path.read_text()))
    pd.DataFrame(summaries).to_csv(OUT/'calibration_stability.csv',index=False)
    event('calibration_stability','complete',models=len(unique),outer_predictions_accessed=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['calibrate','outer','stability']);parser.add_argument('--device',default='cuda');args=parser.parse_args()
    {'calibrate':lambda:calibrate_all(args.device),'outer':lambda:outer(args.device),'stability':diagnostics}[args.command]()
