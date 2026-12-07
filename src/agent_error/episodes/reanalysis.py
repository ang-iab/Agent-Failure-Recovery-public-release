"""Metric-only reanalysis: no training, inference, or threshold fitting."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import write_json,write_jsonl,sha256
from agent_error.evaluation import evaluate
from agent_error.history_analysis import transitions
from .common import OUT,OLD,dataset,event,hashes
from .metrics import VERSION,compare_legacy
from .predictions import load_previous

def flatten(name,plan,seed,target,classification,old,new):
    return {'model':name,'plan':plan,'seed':seed,'target':target,'metric_version':VERSION,
        'macro_f1':classification['macro_f1'],'accuracy':classification['accuracy'],
        'incorrect_f1':classification['per_class']['-1']['f1'],'neutral_f1':classification['per_class']['0']['f1'],
        'argmax_first_error_errors':classification['first_error_accuracy_errors_only'],
        'argmax_first_error_all':classification['first_error_accuracy_all'],
        'argmax_clean_far':classification['clean_trajectory_false_alarm_rate'],
        'legacy_any_post_onset_miss_rate':old['miss_rate_after_onset'],
        **new['counts'],**new['rates'],
        'detected_only_delay_mean':new['detected_only_delay']['mean'],
        'detected_only_delay_median':new['detected_only_delay']['median']}

def changed_records(ex,frame,new,metadata,target):
    bytraj={}
    for e,row in zip(ex,frame.to_dict('records')):bytraj.setdefault(e['trajectory_id'],[]).append((e,row))
    records=[]
    for r in new['trajectory_records']:
        if not (r['legacy_nonincorrect_only_hit'] or (r['strict_error_step_detection'] and not r['first_episode_detection'])):continue
        records.append({**metadata,'target':target,**r,'reason':'legacy detection supported only by non-incorrect flags' if r['legacy_nonincorrect_only_hit'] else 'later episode cannot rescue first-episode miss',
            'steps':[{'example_id':e['example_id'],'ordinal':e['step_index'],'message_index':e['message_index'],
                      'label':e['label'],'incorrect_probability':row['prob_-1'],'threshold':row[f'threshold_{target:g}'],
                      'flag':row['prob_-1']>row[f'threshold_{target:g}']} for e,row in bytraj[r['trajectory_id']]]})
    return records

def run():
    destination=OUT/'fixed_reanalysis';destination.mkdir(exist_ok=True)
    assert (OUT/'metric_tests_initial.log').exists(),'Run hand-computed tests before reanalysis'
    examples,_,n=dataset();parts=json.loads((OUT/'partitions.json').read_text())
    assert sha256(OUT/'partition_manifest.csv')==sha256(OLD/'partition_manifest.csv')
    event('fixed_prediction_reanalysis','running',source_hashes=hashes())
    rows=[];frames={};changed=[];sources={}
    for file in sorted((OLD/'runs').glob('*/complete.json')):
        run=json.loads(file.read_text());plan=run['plan']
        if not (plan.startswith('outer') or plan.startswith('transfer_')):continue
        path=file.parent;frame,ex,run,metrics,cal=load_previous(path,examples,parts[plan]);name=run['config']['name'];seed=run['config']['seed']
        sources[run['run_id']]={p.name:sha256(p) for p in [file,path/'evaluation_predictions.csv',path/'calibration.json',path/'metrics.json']}
        record={'source':str(path),'classification_unchanged':metrics['classification'],
                'argmax_transitions_unchanged':metrics['transitions'],'saved_operating_points_unchanged':metrics['alarm_operating_points'],'episode_operating_points':[]}
        for target in [.1,.2]:
            old,new=compare_legacy(ex,frame['prob_-1'].to_numpy(),frame[f'threshold_{target:g}'].to_numpy())
            previous=next(r['evaluation'] for r in metrics['alarm_operating_points'] if r['calibration']['target']==target)
            for key in ['n_error','n_clean','n_misses','clean_false_alarm_rate','miss_rate_after_onset','premature_alarm_rate','first_error_accuracy_errors','first_error_accuracy_all']:
                assert old[key]==previous[key],(run['run_id'],target,key,old[key],previous[key])
            record['episode_operating_points'].append({'target':target,'calibration':next(r for r in cal['operating_points'] if r['target']==target),'legacy_any_post_onset_alarm':old,'episode_valid':new})
            rows.append(flatten(name,plan,seed,target,metrics['classification']['all'],old,new))
            changed.extend(changed_records(ex,frame,new,{'source_run':run['run_id'],'plan':plan,'seed':seed},target))
        write_json(destination/f'{run["run_id"]}.json',record)
        if plan.startswith('outer'):frames.setdefault((name,seed),[]).append(frame)
    pooled=[]
    previous_pooled=pd.read_csv(OLD/'nested_operating_summary.csv')
    for (name,seed),ff in frames.items():
        assert len(ff)==3
        frame=pd.concat(ff).set_index('example_id').loc[[e['example_id'] for e in examples[:n]]].reset_index()
        assert len(frame)==n and not frame.example_id.duplicated().any()
        classification=evaluate(examples[:n],frame.prediction.to_numpy())
        record={'classification_unchanged':classification,'argmax_transitions':transitions(examples[:n],frame.prediction.to_numpy()),'operating_points':[]}
        for target in [.1,.2]:
            old,new=compare_legacy(examples[:n],frame['prob_-1'].to_numpy(),frame[f'threshold_{target:g}'].to_numpy())
            previous=previous_pooled[(previous_pooled.model==name)&np.isclose(previous_pooled.target,target)].iloc[0]
            assert old['n_misses']==previous.n_misses
            assert np.isclose(old['clean_false_alarm_rate'],previous.clean_false_alarm_rate)
            record['operating_points'].append({'target':target,'legacy_any_post_onset_alarm':old,'episode_valid':new})
            pooled.append(flatten(name,'pooled_original_training_oof',seed,target,classification,old,new))
        write_json(destination/f'pooled__{name}_s{seed}.json',record)
        frame.to_csv(destination/f'pooled__{name}_s{seed}_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'fixed_prediction_comparison.csv',index=False)
    pd.DataFrame(pooled).to_csv(OUT/'fixed_oof_comparison.csv',index=False)
    write_jsonl(OUT/'changed_example_audit.jsonl',changed)
    write_json(OUT/'metric_version_manifest.json',{'version':VERSION,'source_hashes':hashes(),'saved_prediction_sources':sources,
        'new_inference_runs':0,'refits':0,'threshold_changes':0,'original_test_used':False,
        'strict_comparison':'score > original threshold; pooled zero is margin, never probability',
        'legacy_definition':'any alarm at/after first incorrect, even on a subsequent non-incorrect step',
        'episode_definition':'maximal contiguous incorrect-label interval; detection only inside interval; ordinal delays',
        'segment_definition':'maximal non-incorrect block after an episode, classified between episodes or after the last; segment rate means any flag',
        'terminal_definition':'last observed incorrect step is an observed endpoint, not evidence of recovery',
        'validity_checks':['all prediction identities and labels match authorized partition','checkpoint and prediction hashes retained','original calibration records match saved metrics','all old classification and selected monitoring scalars reproduce','strict hits subset of legacy; first-episode hits subset of strict','per-fold thresholds preserved through pooled joins'],
        'runs_reanalyzed':len(sources),'changed_audit_records':len(changed)})
    event('fixed_prediction_reanalysis','complete',runs=len(sources),changed_audit_records=len(changed),no_training=True)
    print(pd.DataFrame(pooled)[['model','target','legacy_any_post_onset_miss_rate','strict_erroneous_trajectory_miss','first_episode_miss_rate','episode_miss_rate','clean_trajectory_far','legacy_nonincorrect_only_hits']].to_string(index=False))

if __name__=='__main__':run()
