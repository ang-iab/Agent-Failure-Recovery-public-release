"""Aggregate predefined development, nested-validation and transfer results."""
from __future__ import annotations
import argparse,json
import numpy as np
import pandas as pd
from agent_error.io import write_json
from agent_error.evaluation import evaluate
from agent_error.history_analysis import group_bootstrap,transitions
from .common import OUT,dataset,CONFIG
from .alarms import monitor,alarm_group_intervals

def flatten(run,metrics,partition):
    c=metrics['classification']['all'];cfg=run['config']
    return {'run_id':run['run_id'],'plan':run['plan'],'model':cfg['name'],'family':cfg['family'],'seed':cfg['seed'],'partition':partition,'n':c['n_steps'],'groups':metrics['groups'],'macro_f1':c['macro_f1'],'accuracy':c['accuracy'],'incorrect_f1':c['per_class']['-1']['f1'],'neutral_f1':c['per_class']['0']['f1'],'correct_f1':c['per_class']['1']['f1'],'incorrect_recall':c['incorrect_recall'],'first_error_errors':c['first_error_accuracy_errors_only'],'first_error_all':c['first_error_accuracy_all'],'clean_far':c['clean_trajectory_false_alarm_rate'],'onset_recall':metrics['transitions']['onset']['value'],'continuing_recall':metrics['transitions']['continuing']['value'],'exit_false_alarm':metrics['transitions']['exit']['value'],'parameters':run['training']['trainable_parameters'],'training_seconds':run['training']['training_seconds'],'inference_seconds':metrics['inference_seconds'],'best_epoch':run['training'].get('best_epoch'),'fit_steps':run['training'].get('fit_steps',run['training'].get('scaler_fit_steps')),'peak_gpu_bytes':run.get('peak_gpu_allocated_bytes',0)}

def summarize():
    examples,u,ntrain=dataset();byid={e['example_id']:e for e in examples};allrows=[];alarmrows=[];domainrows=[];runs={}
    for p in sorted((OUT/'runs').glob('*/complete.json')):
        run=json.loads(p.read_text());runs[run['run_id']]=run;metrics=json.loads((p.parent/'metrics.json').read_text())
        for partition,m in metrics.items():
            allrows.append(flatten(run,m,partition))
            for domain,c in m['classification'].items():
                if domain=='all':continue
                domainrows.append({'run_id':run['run_id'],'plan':run['plan'],'model':run['config']['name'],'partition':partition,'domain':domain,'n':c['n_steps'],'macro_f1':c['macro_f1'],'accuracy':c['accuracy'],'incorrect_f1':c['per_class']['-1']['f1'],'neutral_f1':c['per_class']['0']['f1'],'correct_f1':c['per_class']['1']['f1'],'clean_far':c['clean_trajectory_false_alarm_rate']})
            for operating in m['alarm_operating_points']:
                cal=operating['calibration'];ev=operating['evaluation']
                alarmrows.append({'run_id':run['run_id'],'plan':run['plan'],'model':run['config']['name'],'seed':run['config']['seed'],'partition':partition,'target':cal['target'],'calibration_n_clean':cal['n_clean'],'calibration_clean_groups':cal['n_clean_groups'],'calibration_resolution':cal['resolution'],'calibration_far':cal['calibration_far'],**{k:v for k,v in ev.items() if k not in ['transitions','trajectory_records']},**{f'{k}_rate':v['rate'] for k,v in ev['transitions'].items()}})
    table=pd.DataFrame(allrows);superseded=json.loads((OUT/'superseded_runs.json').read_text())['run_ids'] if (OUT/'superseded_runs.json').exists() else [];table['superseded']=table.run_id.isin(superseded);table.to_csv(OUT/'all_results.csv',index=False);pd.DataFrame(alarmrows).to_csv(OUT/'operating_points.csv',index=False);pd.DataFrame(domainrows).to_csv(OUT/'per_domain_results.csv',index=False)
    dev=table[(table.plan=='screen')&(table.partition=='selection')&~table.superseded];dev.to_csv(OUT/'development_individual.csv',index=False)
    summary=dev.groupby(['model','family']).agg(seeds=('seed','count'),macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),accuracy_mean=('accuracy','mean'),incorrect_f1_mean=('incorrect_f1','mean'),neutral_f1_mean=('neutral_f1','mean'),clean_far_mean=('clean_far','mean'),first_error_mean=('first_error_errors','mean'),parameters=('parameters','first')).reset_index();summary.to_csv(OUT/'development_summary.csv',index=False)
    if not (OUT/'frozen_shortlist.json').exists():return
    manifest=json.loads((OUT/'frozen_shortlist.json').read_text());short=manifest['outer_controls']+manifest['new_shortlist'];boot={};pooled=[];poolalarms=[];alarm_intervals={}
    # Complete-group bootstrap of pooled OOF predictions, separate from mean fold F1.
    outerpred={}
    for cfg in short:
        name=cfg['name'];frames=[];foldscores=[];alarmframes={.1:[],.2:[]}
        for fold in [1,2,3]:
            rid=f'outer{fold}__{name}_s467';path=OUT/'runs'/rid
            if not (path/'complete.json').exists():break
            frame=pd.read_csv(path/'evaluation_predictions.csv');frames.append(frame)
            mm=json.loads((path/'metrics.json').read_text())['evaluation'];foldscores.append(mm['classification']['all']['macro_f1'])
            for op in mm['alarm_operating_points']:
                target=op['calibration']['target'];tmp=frame.copy();tmp['alarm_margin']=tmp['prob_-1']-op['calibration']['threshold'];alarmframes[target].append(tmp)
        if len(frames)!=3:continue
        frame=pd.concat(frames).set_index('example_id').loc[[e['example_id'] for e in examples[:ntrain]]].reset_index();assert len(frame)==ntrain and not frame.example_id.duplicated().any()
        pred=frame.prediction.to_numpy();outerpred[name]=pred;ex=examples[:ntrain];m=evaluate(ex,pred)
        pooled.append({'model':name,'fold_macro_f1_mean':np.mean(foldscores),'fold_macro_f1_sd':np.std(foldscores,ddof=1),'pooled_macro_f1':m['macro_f1'],'pooled_accuracy':m['accuracy'],'incorrect_f1':m['per_class']['-1']['f1'],'neutral_f1':m['per_class']['0']['f1'],'clean_far':m['clean_trajectory_false_alarm_rate'],'first_error_errors':m['first_error_accuracy_errors_only'],'groups':len({e['leakage_group_id'] for e in ex}),'n':ntrain})
        frame.to_csv(OUT/f'oof_{name}.csv',index=False)
        for target,fs in alarmframes.items():
            f=pd.concat(fs).set_index('example_id').loc[frame.example_id];ev=monitor(ex,f.alarm_margin.to_numpy(),0.)
            alarm_intervals[f'outer_{name}_{target}']=alarm_group_intervals(ev['trajectory_records'])
            poolalarms.append({'model':name,'target':target,**{k:v for k,v in ev.items() if k not in ['trajectory_records','transitions']},**{f'{k}_rate':v['rate'] for k,v in ev['transitions'].items()}})
    pd.DataFrame(pooled).to_csv(OUT/'nested_validation_summary.csv',index=False);pd.DataFrame(poolalarms).to_csv(OUT/'nested_operating_summary.csv',index=False)
    comparisons=[('L1_C1',c['name']) for c in manifest['new_shortlist']]+[('E3',c['name']) for c in manifest['new_shortlist'] if c['family'].startswith('W')]
    for left,right in comparisons:
        if left in outerpred and right in outerpred:boot['outer_'+right+'_minus_'+left]=group_bootstrap(examples[:ntrain],[outerpred[left]],[outerpred[right]],replicates=CONFIG['bootstrap_replicates'])
        leftrows=dev[dev.model==left].sort_values('seed');rightrows=dev[dev.model==right].sort_values('seed')
        if len(leftrows) and len(rightrows):
            pp=lambda rows:[pd.read_csv(OUT/'runs'/r.run_id/'selection_predictions.csv').prediction.to_numpy() for r in rows.itertuples()]
            boot['dev_'+right+'_minus_'+left]=group_bootstrap(examples[ntrain:],pp(leftrows),pp(rightrows),replicates=CONFIG['bootstrap_replicates'])
    write_json(OUT/'paired_group_intervals.json',boot)
    for r in runs.values():
        if r['plan']=='screen' and r['config']['name'] in {c['name'] for c in short} and r['config']['seed']==467 or r['plan'].startswith('transfer_'):
            key='selection' if r['plan']=='screen' else 'evaluation'
            mm=json.loads((OUT/'runs'/r['run_id']/'metrics.json').read_text())[key]
            for op in mm['alarm_operating_points']:
                alarm_intervals[r['run_id']+'_'+str(op['calibration']['target'])]=alarm_group_intervals(op['evaluation']['trajectory_records'])
    write_json(OUT/'alarm_group_intervals.json',alarm_intervals)
    transfer=table[table.plan.str.startswith('transfer_')&(table.partition=='evaluation')];transfer.to_csv(OUT/'transfer_summary.csv',index=False)
    if len(transfer):transfer.groupby('model').agg(domains=('plan','count'),domain_macro_f1_mean=('macro_f1','mean'),domain_macro_f1_sd=('macro_f1','std'),domain_clean_far_mean=('clean_far','mean')).to_csv(OUT/'transfer_domain_average.csv')
    print(summary.to_string(index=False));print('nested',pd.DataFrame(pooled).to_string(index=False))

if __name__=='__main__':summarize()
