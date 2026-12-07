"""Paired whole-component intervals conditional on fixed, seed-specific fits."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from .metrics import episode_metrics

RATES = {
    'episode_detection_rate': ('detected_episodes','episodes'),
    'episode_onset_recall': ('onset_flags','episodes'),
    'first_episode_detection_rate': ('first_episodes_detected','error_trajectories'),
    'strict_erroneous_trajectory_detection': ('strict_detected_error_trajectories','error_trajectories'),
    'exit_false_alarm_rate': ('exit_false_flags','observed_exits'),
    'clean_trajectory_far': ('clean_false_alarm_trajectories','clean_trajectories'),
    'premature_alarm_trajectory_rate': ('premature_trajectories','error_trajectories')}
METRICS = ['macro_f1'] + list(RATES)

def seed_summary(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """Summarize metrics, not probabilities. SD uses n-1; one seed has no SD."""
    rows=[]
    for identity, subset in frame.groupby(keys,dropna=False):
        if not isinstance(identity,tuple):identity=(identity,)
        assert not subset.seed.duplicated().any()
        row=dict(zip(keys,identity));row['n_seeds']=len(subset)
        for metric in metrics:
            row[metric+'_mean']=float(subset[metric].mean())
            row[metric+'_sd']=float(subset[metric].std(ddof=1)) if len(subset)>1 else None
        rows.append(row)
    return pd.DataFrame(rows)

def group_statistics(examples, frames, target):
    """One sufficient-statistics row contains every trajectory in a component."""
    groups=defaultdict(list)
    for i,e in enumerate(examples):groups[e['leakage_group_id']].append(i)
    result=np.zeros((len(groups),len(frames),9+2*len(RATES)),dtype=float)
    for g,(_,ids) in enumerate(sorted(groups.items())):
        ex=[examples[i] for i in ids]
        for s,frame in enumerate(frames):
            assert frame.example_id.tolist()==[e['example_id'] for e in examples]
            subset=frame.iloc[ids]
            result[g,s,:9]=confusion_matrix([e['label'] for e in ex],subset.prediction,labels=[-1,0,1]).ravel()
            counts=episode_metrics(ex,subset['prob_-1'].to_numpy(),subset[f'threshold_{target:g}'].to_numpy())['counts']
            result[g,s,9:]=[counts[k] for pair in RATES.values() for k in pair]
    return sorted(groups),result

def metrics_from_statistics(stats):
    cm=stats[...,:9].reshape(*stats.shape[:-1],3,3)
    denom=cm.sum(-1)+cm.sum(-2);tp=np.diagonal(cm,axis1=-2,axis2=-1)
    f1=np.divide(2*tp,denom,out=np.zeros_like(tp),where=denom>0).mean(-1)
    pairs=stats[...,9:].reshape(*stats.shape[:-1],len(RATES),2)
    rates=np.divide(pairs[...,0],pairs[...,1],out=np.full(pairs.shape[:-1],np.nan),where=pairs[...,1]>0)
    return np.concatenate([f1[...,None],rates],axis=-1)

def paired_interval(groups, left, right, *, seed=947, replicates=2000):
    assert len(groups)==len(set(groups))==left.shape[0]==right.shape[0]
    original_seeds=[left.shape[1],right.shape[1]]
    if left.shape[1]==1 and right.shape[1]>1:left=np.repeat(left,right.shape[1],axis=1)
    if right.shape[1]==1 and left.shape[1]>1:right=np.repeat(right,left.shape[1],axis=1)
    assert left.shape==right.shape
    def difference(l,r):return (metrics_from_statistics(r)-metrics_from_statistics(l)).mean(axis=0)
    point=difference(left.sum(0),right.sum(0));rng=np.random.default_rng(seed);values=[]
    for _ in range(replicates):
        sampled=rng.integers(len(groups),size=len(groups))
        values.append(difference(left[sampled].sum(0),right[sampled].sum(0)))
    values=np.asarray(values)
    return {'n_groups':len(groups),'replicates':replicates,'bootstrap_seed':seed,
        'actual_trained_seeds_left_right':original_seeds,'resampling_unit':'complete task/duplicate component',
        'estimand':'mean seed-specific metric difference, right minus left, within each paired component resample',
        'conditional_note':'Fixed fitted models and seeds; adaptive dataset reuse and selection not corrected. No probability ensemble.',
        'metrics':{name:{'difference':float(point[j]),'ci95_percentile':np.nanquantile(values[:,j],[.025,.975]).tolist(),
                         'defined_replicates':int(np.isfinite(values[:,j]).sum())} for j,name in enumerate(METRICS)}}
