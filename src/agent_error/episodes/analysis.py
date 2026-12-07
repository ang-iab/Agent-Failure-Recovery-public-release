"""Authorized OOF and development analysis, with seed-specific pooling."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import write_json,sha256
from agent_error.evaluation import evaluate_by_domain
from agent_error.history_analysis import transitions
from .common import OUT,CONFIG,dataset,event,hashes
from .metrics import compare_legacy
from .predictions import validate_frame
from .reanalysis import flatten
from .uncertainty import group_statistics,paired_interval,seed_summary

def read_run(rid,examples,ids,part):
    path=OUT/'runs'/rid;run=json.loads((path/'complete.json').read_text())
    assert sha256(Path(run['checkpoint']))==run['checkpoint_sha256']
    frame=pd.read_csv(path/f'{part}_predictions.csv',float_precision='round_trip')
    ex=[examples[i] for i in ids];validate_frame(frame,ex)
    cal=json.loads((path/'calibration.json').read_text())
    assert not set(cal['group_ids']) & {e['leakage_group_id'] for e in ex}
    for entry in cal['operating_points']:frame[f'threshold_{entry["target"]:g}']=entry['threshold']
    frame['plan']=run['plan'];frame['seed']=run['config']['seed']
    return frame,run

def record(ex,frame,method,plan,seed,fold_mean=None):
    classification=evaluate_by_domain(ex,frame.prediction.to_numpy())
    argmax=transitions(ex,frame.prediction.to_numpy());rows=[];full={'classification':classification,'argmax_transitions':argmax,'operating_points':[]}
    for target in CONFIG['calibration_targets']:
        scores=frame['prob_-1'].to_numpy();thresholds=frame[f'threshold_{target:g}'].to_numpy()
        old,new=compare_legacy(ex,scores,thresholds)
        alarm_transitions=transitions(ex,np.where(scores>thresholds,-1,1))
        row=flatten(method,plan,seed,target,classification['all'],old,new)
        row.update({'fold_mean_macro_f1':fold_mean,**{f'argmax_{k}':v['value'] for k,v in argmax.items()},
                    **{f'alarm_{k}':v['value'] for k,v in alarm_transitions.items()}})
        rows.append(row)
        full['operating_points'].append({'target':target,'legacy_any_post_onset_alarm':old,'episode_valid':new,'alarm_transitions':alarm_transitions})
    return rows,full

def run(bootstrap=True):
    examples,_,n=dataset();train=examples[:n];parts=json.loads((OUT/'partitions.json').read_text())
    directory=OUT/'analysis';directory.mkdir(exist_ok=True);fold_rows=[];pooled_rows=[];allframes={};selected=[]
    for file in sorted((OUT/'choices').glob('outer*__*_s*.json')):
        choice=json.loads(file.read_text());method=choice['method'];seed=choice['seed'];plan=choice['plan']
        frame,run=read_run(choice['selected_run'],examples,parts[plan]['evaluation'],'evaluation')
        assert run['outer_evaluated'] and run['plan']==plan and run['config']['seed']==seed
        assert run['config']==choice['selected_config'] and run['checkpoint_sha256']==choice['selected_checkpoint_sha256']
        frame['selected_run']=choice['selected_run']
        rows,_=record([examples[i] for i in parts[plan]['evaluation']],frame,method,plan,seed);fold_rows.extend(rows)
        allframes.setdefault(method,{}).setdefault(seed,[]).append(frame)
        selected.append({'model':method,'seed':seed,'plan':plan,'run_id':run['run_id'],'learning_rate':run['config']['learning_rate'],
                         'best_epoch':run['training']['best_epoch'],'inner_macro_f1':run['selection_macro_f1'],'outer_macro_f1':run['evaluation_macro_f1'],
                         'training_reused':run['training_reused'],'parameters':run['training']['trainable_parameters']})
    fold_frame=pd.DataFrame(fold_rows)
    for method,seeds in allframes.items():
        assert sorted(seeds)==CONFIG['seeds'],f'Incomplete seeds: {method}'
        for seed,frames in seeds.items():
            assert len(frames)==3,f'Incomplete folds: {method} {seed}'
            frame=pd.concat(frames).set_index('example_id').loc[[e['example_id'] for e in train]].reset_index()
            validate_frame(frame,train);assert not frame.example_id.duplicated().any()
            assert (frame.groupby('leakage_group_id').plan.nunique()==1).all()
            assert frame.seed.nunique()==1 and frame.seed.iloc[0]==seed
            mean=fold_frame[(fold_frame.model==method)&(fold_frame.seed==seed)&np.isclose(fold_frame.target,.1)].macro_f1.mean()
            rows,full=record(train,frame,method,'pooled_training_oof',seed,float(mean));pooled_rows.extend(rows)
            write_json(directory/f'pooled__{method}_s{seed}.json',full);frame.to_csv(directory/f'pooled__{method}_s{seed}_predictions.csv',index=False)
            allframes[method][seed]=frame
    # L1 is the exact one-fit-per-fold, seed-467 historical reference, not three fits.
    references=list((OUT/'fixed_reanalysis').glob('pooled__L1*_s467_predictions.csv'))
    assert len(references)==1
    l1=pd.read_csv(references[0],float_precision='round_trip');validate_frame(l1,train)
    rows,full=record(train,l1,'L1','pooled_training_oof',467);pooled_rows.extend(rows);allframes['L1']={467:l1}
    write_json(directory/'pooled__L1_s467.json',full)
    pooled=pd.DataFrame(pooled_rows);pooled.to_csv(OUT/'nested_seed_results.csv',index=False)
    fold_frame.to_csv(OUT/'nested_fold_results.csv',index=False);pd.DataFrame(selected).to_csv(OUT/'nested_selection.csv',index=False)
    metrics=['macro_f1','fold_mean_macro_f1','accuracy','incorrect_f1','neutral_f1','argmax_first_error_errors','argmax_first_error_all','argmax_clean_far',
             'episode_detection_rate','episode_miss_rate','episode_onset_recall','first_episode_detection_rate','strict_erroneous_trajectory_detection',
             'clean_trajectory_far','exit_false_alarm_rate','premature_alarm_trajectory_rate','alarm_continuing','argmax_onset','argmax_continuing','argmax_exit',
             'episode_detection_within_1','episode_detection_within_3','detected_only_delay_mean']
    summary=seed_summary(pooled,['model','target'],metrics);summary.to_csv(OUT/'nested_summary.csv',index=False)
    screen=[];cost=[];calibration=[]
    for file in sorted((OUT/'runs').glob('*/complete.json')):
        run=json.loads(file.read_text());cfg=run['config'];rid=run['run_id'];method=cfg.get('method',cfg['family'])
        cost.append({'run_id':rid,'model':method,'seed':cfg['seed'],'plan':run['plan'],'training_reused':run['training_reused'],
            'stage_training_seconds':run['stage_training_seconds'],'original_fit_seconds':run['training']['training_seconds'],
            'parameters':run['training']['trainable_parameters'],'best_epoch':run['training']['best_epoch'],
            'peak_gpu_bytes':run['peak_gpu_bytes'],'process_peak_rss_bytes':run['process_peak_rss_bytes'],
            'selection_inference_seconds':json.loads((file.parent/'metrics.json').read_text())['selection']['inference_seconds']})
        for cal in json.loads((file.parent/'calibration.json').read_text())['operating_points']:
            calibration.append({'run_id':rid,'model':method,'plan':run['plan'],'seed':cfg['seed'],**cal})
        if run['plan']!='screen':continue
        frame,_=read_run(rid,examples,parts['screen']['selection'],'selection')
        rows,full=record([examples[i] for i in parts['screen']['selection']],frame,method,'development',cfg['seed']);screen.extend(rows)
        write_json(directory/f'dev__{rid}.json',full)
    dev=pd.DataFrame(screen);dev.to_csv(OUT/'development_results.csv',index=False)
    seed_summary(dev,['model','target'],[k for k in metrics if k!='fold_mean_macro_f1']).to_csv(OUT/'development_summary.csv',index=False)
    pd.DataFrame(cost).to_csv(OUT/'costs.csv',index=False);pd.DataFrame(calibration).to_csv(OUT/'calibration_records.csv',index=False)
    contrasts=[('Wh','Wg'),('E3','Wh'),('E3','Wg')]+[('L1',m) for m in ['Wh','Wg','E3']]
    promoted=OUT/'promotion_manifest.json'
    if promoted.exists():
        pp=json.loads(promoted.read_text())['promoted_configs']
        for c in pp:
            if c['method'] not in allframes:continue
            contrasts.append((c['family'],c['method']))
            if c['features']=='relations' and not c['objective']:contrasts.append((c['family']+'_nonrel',c['method']))
    intervals=[];table=[]
    if bootstrap:
        for target in CONFIG['calibration_targets']:
            cache={}
            for method,seeds in allframes.items():cache[method]=group_statistics(train,[seeds[s] for s in sorted(seeds)],target)
            for left,right in contrasts:
                groups,l=cache[left];gg,r=cache[right];assert groups==gg
                interval=paired_interval(groups,l,r,seed=CONFIG['bootstrap_seed'],replicates=CONFIG['bootstrap_replicates'])
                interval.update(left=left,right=right,target=target);intervals.append(interval)
                for metric,v in interval['metrics'].items():table.append({'left':left,'right':right,'target':target,'metric':metric,
                    'difference':v['difference'],'ci_lower':v['ci95_percentile'][0],'ci_upper':v['ci95_percentile'][1]})
        write_json(OUT/'paired_component_intervals.json',intervals);pd.DataFrame(table).to_csv(OUT/'paired_component_intervals.csv',index=False)
    write_json(OUT/'analysis_manifest.json',{'source_hashes':hashes(),'original_test_used':False,'prediction_ensemble':False,
        'pooling':'Three folds pooled separately per seed; mean/sample SD of seed metrics. Fold means retained separately.',
        'models':{m:sorted(s) for m,s in allframes.items()},'planned_contrasts':contrasts,'bootstrap_completed':bootstrap})
    event('analysis','complete',models=list(allframes),bootstrap=bootstrap)
    print(summary[np.isclose(summary.target,.1)][['model','n_seeds','macro_f1_mean','macro_f1_sd','episode_detection_rate_mean','episode_onset_recall_mean','clean_trajectory_far_mean','exit_false_alarm_rate_mean']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--no-bootstrap',action='store_true');run(not p.parse_args().no_bootstrap)
