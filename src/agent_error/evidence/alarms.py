"""Incorrect-score monitoring; calibration is separate from argmax classification."""
from collections import defaultdict
import numpy as np
from agent_error.history_analysis import transition_categories

def trajectories(examples):
    groups=defaultdict(list)
    for i,e in enumerate(examples): groups[e['trajectory_id']].append(i)
    return [sorted(ids,key=lambda i:examples[i]['step_index']) for ids in groups.values()]

def calibrate(examples,scores,target):
    """Alarm iff score > threshold; ties conservative. Empirical clean-trajectory constraint."""
    clean=[ids for ids in trajectories(examples) if all(examples[i]['label']!=-1 for i in ids)]
    if not clean: return {'threshold':1.0,'target':target,'n_clean':0,'n_clean_groups':0,'resolution':None,'calibration_far':None,'unavailable':True}
    maxima=np.sort([max(scores[ids]) for ids in clean]); allowance=int(np.floor(target*len(clean)))
    threshold=float(maxima[len(clean)-allowance-1])
    return {'threshold':threshold,'target':target,'n_clean':len(clean),'n_clean_groups':len({examples[ids[0]]['leakage_group_id'] for ids in clean}),'resolution':1/len(clean),'calibration_far':float(np.mean(maxima>threshold)),'allowed_false_alarms':allowance,'unavailable':False}

def monitor(examples,scores,threshold):
    scores=np.asarray(scores); alarms=scores>threshold
    clean=[]; error=[]; rows=[]
    for ids in trajectories(examples):
        truth=[j for j,i in enumerate(ids) if examples[i]['label']==-1]
        alarm=[j for j,i in enumerate(ids) if alarms[i]]
        onset=truth[0] if truth else None; first=alarm[0] if alarm else None
        r={'trajectory_id':examples[ids[0]]['trajectory_id'],'group':examples[ids[0]]['leakage_group_id'],'clean':not truth,'false_alarm':bool(alarm) if not truth else None,'exact':first==onset,'premature':bool(onset is not None and first is not None and first<onset),'delay':None,'miss':None}
        if truth:
            after=[a for a in alarm if a>=onset]
            r['miss']=not after;r['delay']=after[0]-onset if after else None
            r['remaining_steps']=len(ids)-onset
            error.append(r)
        else: clean.append(r)
        rows.append(r)
    cats=np.array(transition_categories(examples)); tran={}
    for c in ['onset','continuing','exit']:
        ix=np.flatnonzero(cats==c)
        tran[c]={'n':len(ix),'groups':len({examples[i]['leakage_group_id'] for i in ix}),'rate':float(alarms[ix].mean()) if len(ix) else None}
    delays=[r['delay'] for r in error if r['delay'] is not None]
    mean=lambda rs,k:float(np.mean([r[k] for r in rs])) if rs else None
    return {'threshold':float(threshold),'n_steps':len(examples),'n_groups':len({e['leakage_group_id'] for e in examples}),'n_clean':len(clean),'n_clean_groups':len({r['group'] for r in clean}),'n_error':len(error),'clean_false_alarm_rate':mean(clean,'false_alarm'),'first_error_accuracy_errors':mean(error,'exact'),'first_error_accuracy_all':mean(rows,'exact'),'premature_alarm_rate':mean(error,'premature'),'miss_rate_after_onset':mean(error,'miss'),'n_misses':sum(r['miss'] for r in error),'mean_delay_detected_only':float(np.mean(delays)) if delays else None,'median_delay_detected_only':float(np.median(delays)) if delays else None,'mean_delay_lower_bound_including_misses':float(np.mean([r['remaining_steps'] if r['miss'] else r['delay'] for r in error])) if error else None,'no_alarm_degenerate':not bool(alarms.any()),'alarm_steps':int(alarms.sum()),'transitions':tran,'trajectory_records':rows}

def alarm_group_intervals(records,seed=947,replicates=2000):
    """Fixed decisions; resample whole task/duplicate groups, preserving all rollouts."""
    bygroup=defaultdict(list)
    for r in records:bygroup[r['group']].append(r)
    groups=sorted(bygroup);counts=[]
    for g in groups:
        rs=bygroup[g];clean=[r for r in rs if r['clean']];error=[r for r in rs if not r['clean']]
        counts.append([sum(r['false_alarm'] for r in clean),len(clean),sum(r['premature'] for r in error),len(error),sum(r['miss'] for r in error)])
    counts=np.array(counts);rng=np.random.default_rng(seed);values=[]
    for _ in range(replicates):
        c=counts[rng.integers(0,len(groups),len(groups))].sum(0)
        values.append([c[0]/c[1] if c[1] else np.nan,c[2]/c[3] if c[3] else np.nan,c[4]/c[3] if c[3] else np.nan])
    values=np.array(values)
    return {'groups':len(groups),'clean_groups':sum(any(r['clean'] for r in bygroup[g]) for g in groups),'replicates':replicates,'seed':seed,'ci95':{name:np.nanquantile(values[:,j],[.025,.975]).tolist() if np.isfinite(values[:,j]).any() else None for j,name in enumerate(['clean_false_alarm_rate','premature_alarm_rate','miss_rate_after_onset'])},'invalid_replicates_without_clean':int(np.isnan(values[:,0]).sum()),'note':'Task-sampling intervals conditional on fixed models and calibrated thresholds; do not account for adaptive model selection.'}
