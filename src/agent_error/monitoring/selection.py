"""Pure selection/calibration functions: no files, training or evaluation access."""
from __future__ import annotations
import numpy as np
from agent_error.evidence.alarms import calibrate,trajectories
from agent_error.episodes.metrics import episode_metrics
from agent_error.evaluation import evaluate

def threshold(examples,scores,target):
    scores=np.asarray(scores);assert np.isfinite(scores).all()
    info=calibrate(examples,scores,target)
    if info['unavailable']:return dict(info,threshold=None,clean_maximum_ties=None)
    maxima=[float(scores[ids].max()) for ids in trajectories(examples) if all(examples[i]['label']!=-1 for i in ids)]
    info['clean_maximum_ties']=sum(v==info['threshold'] for v in maxima)
    info['distinct_clean_maxima']=len(set(maxima))
    return info

def summarize_candidate(examples,probs):
    classification=evaluate(examples,probs.argmax(1)-1)
    cal=threshold(examples,probs[:,0],.1)
    mon=None if cal['unavailable'] else episode_metrics(examples,probs[:,0],cal['threshold'])
    timely=mon['rates']['episode_detection_within_1'] if mon else None
    return dict(macro_f1=classification['macro_f1'],provisional_calibration=cal,
        timely=timely,episodes=mon['counts']['episodes'] if mon else 0,
        no_alarm=not bool((probs[:,0]>cal['threshold']).any()) if mon else None)

def stable_key(c):return (c.get('C',c.get('learning_rate',0)),c['epoch'],c['candidate_id'])

def choose(candidates):
    assert candidates and len({c['candidate_id'] for c in candidates})==len(candidates)
    assert len({c['selection_ids_hash'] for c in candidates})==1
    f=min(candidates,key=lambda c:(-c['macro_f1'],*stable_key(c)))
    valid=[c for c in candidates if c['timely'] is not None]
    m=min(valid,key=lambda c:(-c['timely'],-c['macro_f1'],*stable_key(c))) if valid else f
    return {'F':f,'M':m,'monitoring_fallback':not bool(valid),
            'all_valid_timely_zero':bool(valid) and all(c['timely']==0 for c in valid),
            'same_checkpoint':f['checkpoint_sha256']==m['checkpoint_sha256'],
            'common_candidates':[{k:c[k] for k in ['candidate_id','checkpoint_sha256','selection_probability_sha256']} for c in candidates]}
