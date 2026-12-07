"""Global selection freeze, C-only calibration freeze, then one outer round."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from agent_error.io import sha256,write_json
from agent_error.evidence.training import MemoryInputs
from agent_error.evaluation import evaluate_by_domain
from agent_error.history_analysis import transitions
from agent_error.monitoring.selection import threshold
from agent_error.monitoring.evaluate import META,monitored
from .common import OUT,ART,ScopedData,event,once,source_hashes
from .models import ComparisonWh,FeatureInputs,predict

CFG=json.loads(Path('configs/final_consistency/protocol.json').read_text())

def freeze_selection():
    assert not (OUT/'selection_manifest.json').exists()
    frozen=json.loads((OUT/'protocol_freeze.json').read_text())
    for path,h in frozen['source_hashes'].items():assert sha256(Path(path))==h,path
    banks=[];choices=[]
    for plan in ['screen','outer1','outer2','outer3']:
        for family in CFG['new_bank_families']:
            for seed in ([467] if plan=='screen' else CFG['seeds']):
                candidates=[]
                for rate in CFG['learning_rates']:
                    bid=f'{plan}__{family}__seed{seed}__rate{rate:g}';path=OUT/'banks'/bid/'complete.json'
                    b=json.loads(path.read_text());assert b['epochs_run']==20 and len(b['candidates'])==20
                    banks.append({'bank_id':bid,'manifest':str(path),'sha256':sha256(path),'seconds':b['training_and_selection_seconds']})
                    candidates+=b['candidates']
                assert len({c['selection_ids_hash'] for c in candidates})==1
                selected=min(candidates,key=lambda c:(-c['macro_f1'],c['learning_rate'],c['epoch'],c['candidate_id']))
                for c in candidates:
                    assert sha256(Path(c['checkpoint']))==c['checkpoint_sha256']
                    assert sha256(Path(c['selection_probability_path']))==c['selection_probability_sha256']
                choices.append({**selected,'reuse':False})
    references=json.loads((OUT/'reuse_refit_manifest.json').read_text())['choices']
    choices += [{**c,'reuse':True} for c in references]
    once(OUT/'candidate_bank_manifest.json',{'new_banks':banks,'reused_reference_candidates':references,
        'new_training_banks':len(banks),'new_checkpoint_candidates':20*len(banks),'protocol_freeze_sha256':sha256(OUT/'protocol_freeze.json')})
    once(OUT/'selection_manifest.json',{'choices':choices,'selection':'S macro-F1; smaller LR/C, earlier epoch, candidate ID',
        'primary_contrast':['Wh_both','Wh'],'candidate_bank_sha256':sha256(OUT/'candidate_bank_manifest.json'),
        'all_choices_frozen_before_C':True,'development_review_family':'Wh_both','representative_seed':467,
        'analysis_source_hashes':source_hashes()})
    event('selection','frozen',choices=len(choices))

def predict_selected(data,c,part,memory):
    indices,ex=data.load(c['plan'],part);path=ART/'selected'/c['candidate_id']/f'{part}.npz'
    assert sha256(Path(c['checkpoint']))==c['checkpoint_sha256']
    if path.exists():
        with np.load(path) as z:assert z['ids'].tolist()==[e['example_id'] for e in ex];p=z['probabilities'].copy()
        return ex,p,0.,True
    t0=time.perf_counter()
    if c['reuse']:
        source=Path('artifacts/monitoring_selection/selected')/c['candidate_id']/f'{part}.npz'
        with np.load(source) as z:assert z['ids'].tolist()==[e['example_id'] for e in ex];p=z['probabilities'].copy()
        event(c['candidate_id'],'exact_prediction_reuse',partition=part,source=str(source),sha256=sha256(source))
    else:
        cp=torch.load(c['checkpoint'],map_location='cpu',weights_only=False)
        assert cp['feature_manifest_sha256']==sha256(OUT/'feature_manifest.json')
        assert cp['fit_indices']==data.plans[c['plan']]['fit']
        model=ComparisonWh(c['family']);model.load_state_dict(cp['state'])
        inputs=FeatureInputs(data.u,cp['fit_indices'],c['family'],cp['scalers'],memory)
        p=predict(model,inputs,indices)
    elapsed=time.perf_counter()-t0;path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,ids=np.array([e['example_id'] for e in ex]),probabilities=p)
    event(c['candidate_id'],'prediction_saved',partition=part,seconds=elapsed,hash=sha256(path),reused=c['reuse'])
    return ex,p,elapsed,c['reuse']

def calibration():
    assert not (OUT/'calibration_manifest.json').exists()
    choices=json.loads((OUT/'selection_manifest.json').read_text())['choices']
    data=ScopedData();torch.set_num_threads(2);memory=MemoryInputs(data.u,'cpu');items={}
    old=json.loads(Path('results/monitoring_selection/calibration_manifest.json').read_text())
    for c in choices:
        cid=c['candidate_id'];ex,p,seconds,reused=predict_selected(data,c,'calibration',memory)
        thresholds={str(a):threshold(ex,p[:,0],a) for a in CFG['calibration_targets']}
        if reused:
            previous=old['items'][cid];assert previous['checkpoint_sha256']==c['checkpoint_sha256']
            assert previous['calibration_ids']==[e['example_id'] for e in ex]
            assert thresholds==previous['thresholds'],'Reference thresholds must be identical'
        items[cid]={'checkpoint_sha256':c['checkpoint_sha256'],'calibration_ids':[e['example_id'] for e in ex],
            'calibration_components':sorted({e['leakage_group_id'] for e in ex}),'thresholds':thresholds,
            'seconds':seconds,'reused_predictions':reused}
    once(OUT/'calibration_manifest.json',{'selection_sha256':sha256(OUT/'selection_manifest.json'),'items':items,
        'strict_comparison':True,'targets':CFG['calibration_targets'],'all_thresholds_frozen_before_E':True})
    event('calibration','frozen',selected_checkpoints=len(items))

def frame(ex,p,c,cal):
    f=pd.DataFrame([{k:e[k] for k in META} for e in ex]);f['prediction']=p.argmax(1)-1
    for j,label in enumerate([-1,0,1]):f[f'prob_{label}']=p[:,j].astype(np.float64)
    for a in CFG['calibration_targets']:f[f'threshold_{a:g}']=cal['thresholds'][str(a)]['threshold']
    f['plan']=c['plan'];f['family']=c['family'];f['seed']=c['seed'];f['candidate_id']=c['candidate_id']
    return f

def outer():
    assert not (OUT/'outer_complete.json').exists(),'Use fixed saved predictions after this one round'
    choices=json.loads((OUT/'selection_manifest.json').read_text())['choices'];cal=json.loads((OUT/'calibration_manifest.json').read_text())
    assert cal['selection_sha256']==sha256(OUT/'selection_manifest.json')
    data=ScopedData();torch.set_num_threads(2);memory=MemoryInputs(data.u,'cpu');paths={};devpaths={}
    for c in choices:
        cid=c['candidate_id'];cm=cal['items'][cid]
        if c['plan']=='screen':
            _,ex=data.load('screen','selection')
            with np.load(c['selection_probability_path']) as z:assert z['ids'].tolist()==[e['example_id'] for e in ex];p=z['probabilities'].copy()
            seconds=0.;reused=True;part='development'
        else:ex,p,seconds,reused=predict_selected(data,c,'evaluation',memory);part='evaluation'
        f=frame(ex,p,c,cm);dest=OUT/'selected'/cid;dest.mkdir(parents=True,exist_ok=True)
        f.to_csv(dest/f'{part}_predictions.csv',index=False)
        ms={str(a):monitored(ex,p,cm['thresholds'][str(a)]['threshold']) for a in CFG['calibration_targets']}
        write_json(dest/'metrics.json',{'classification':evaluate_by_domain(ex,p.argmax(1)-1),'argmax_transitions':transitions(ex,p.argmax(1)-1),
            'monitoring':ms,'inference_seconds':seconds,'reused_predictions':reused,'partition':part})
        (devpaths if part=='development' else paths)[cid]=str(dest/f'{part}_predictions.csv')
    once(OUT/'outer_complete.json',{'predictions':paths,'development_predictions':devpaths,
        'selection_sha256':sha256(OUT/'selection_manifest.json'),'calibration_sha256':sha256(OUT/'calibration_manifest.json'),
        'new_outer_inferences':sum(not c['reuse'] and c['plan']!='screen' for c in choices),'test_access':False})
    event('outer','complete',outer_selected_models=len(paths),development_models=len(devpaths))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['select','calibrate','outer']);a=p.parse_args()
    {'select':freeze_selection,'calibrate':calibration,'outer':outer}[a.command]()
