"""Prespecified summaries of fixed, seed-specific outer predictions."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support,accuracy_score
from agent_error.io import write_json
from agent_error.evaluation import evaluate_by_domain
from agent_error.episodes.uncertainty import seed_summary
from agent_error.monitoring.evaluate import META,monitored
from agent_error.monitoring.analysis import statistics,bootstrap
from .common import OUT,event

def analyze():
    done=json.loads((OUT/'outer_complete.json').read_text());sel=json.loads((OUT/'selection_manifest.json').read_text())['choices']
    cal=json.loads((OUT/'calibration_manifest.json').read_text())['items'];features=json.loads((OUT/'feature_manifest.json').read_text())
    availability=pd.read_csv(Path(features['root'])/'availability.csv').set_index('example_id')
    frames={};fold=[];diagnostics=[];dev=[]
    for c in sel:
        cid=c['candidate_id'];isdev=c['plan']=='screen';path=(done['development_predictions'] if isdev else done['predictions'])[cid]
        f=pd.read_csv(path,float_precision='round_trip');m=json.loads((OUT/'selected'/cid/'metrics.json').read_text());cls=m['classification']['all']
        if not isdev:frames.setdefault((c['family'],c['seed']),[]).append(f)
        for a in [.1,.2]:
            row={'family':c['family'],'seed':c['seed'],'plan':c['plan'],'target':a,'macro_f1':cls['macro_f1'],'accuracy':cls['accuracy'],**m['monitoring'][str(a)]['rates']}
            (dev if isdev else fold).append(row)
            diagnostics.append({**row,'candidate_id':cid,'epoch':c['epoch'],'learning_rate':c.get('learning_rate'),'C':c.get('C'),
                'parameters':c['parameters'],'selection_macro_f1':c['macro_f1'],'calibration_threshold':cal[cid]['thresholds'][str(a)]['threshold'],
                'clean_calibration_trajectories':cal[cid]['thresholds'][str(a)]['n_clean'],
                'clean_calibration_components':cal[cid]['thresholds'][str(a)]['n_clean_groups'],'reused_reference':c['reuse']})
    root=OUT/'pooled';root.mkdir(exist_ok=True);pooled={};rows=[];perclass=[];subset=[];domain=[]
    for (family,seed),fs in frames.items():
        f=pd.concat(fs).sort_values(['trajectory_id','step_index']).reset_index(drop=True)
        assert len(f)==5959 and not f.example_id.duplicated().any();pooled[family,seed]=f
        f.to_csv(root/f'{family}_seed{seed}_predictions.csv',index=False)
        ex=f[META].to_dict('records');p=f[['prob_-1','prob_0','prob_1']].to_numpy();cls=evaluate_by_domain(ex,f.prediction.to_numpy());ms={}
        for d,metrics in cls.items():
            domain.append({'family':family,'seed':seed,'domain':d,'macro_f1':metrics['macro_f1'],'accuracy':metrics['accuracy'],'steps':metrics['n_steps']})
            for label,v in metrics['per_class'].items():perclass.append({'family':family,'seed':seed,'domain':d,'label':int(label),**v})
        for a in [.1,.2]:
            mon=monitored(ex,p,f[f'threshold_{a:g}'].to_numpy());ms[str(a)]=mon
            rows.append({'family':family,'seed':seed,'target':a,'macro_f1':cls['all']['macro_f1'],'accuracy':cls['all']['accuracy'],
                'incorrect_f1':cls['all']['per_class']['-1']['f1'],'neutral_f1':cls['all']['per_class']['0']['f1'],
                'argmax_first_error':cls['all']['first_error_accuracy_errors_only'],**mon['rates'],
                'detected_only_delay':mon['detected_only_delay']['mean'],'missed_episodes':mon['counts']['missed_episodes']})
        write_json(root/f'{family}_seed{seed}_metrics.json',{'classification':cls,'monitoring':ms})
        av=availability.loc[f.example_id].reset_index();assert av.example_id.tolist()==f.example_id.tolist()
        masks={'schema_available':av.schema_available,'schema_violation':av.schema_violation,'revision_available':av.revision_available,
               'prior_structured_error_pair':av.prior_structured_error,'both_unavailable':~av.schema_available & ~av.revision_available}
        for name,mask in masks.items():
            sf=f[mask.to_numpy()];pr,re,f1,support=precision_recall_fscore_support(sf.label,sf.prediction,labels=[-1,0,1],zero_division=0)
            subset.append({'family':family,'seed':seed,'subset':name,'steps':len(sf),'components':sf.leakage_group_id.nunique(),
                'macro_f1':float(f1.mean()),'accuracy':float(accuracy_score(sf.label,sf.prediction)) if len(sf) else None,
                **{f'f1_{k}':float(v) for k,v in zip([-1,0,1],f1)},**{f'support_{k}':int(v) for k,v in zip([-1,0,1],support)}})
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'pooled_seed_metrics.csv',index=False)
    seed_summary(frame,['family','target'],[k for k in frame if k not in ['family','seed','target']]).to_csv(OUT/'pooled_summary.csv',index=False)
    for name,records in [('fold_metrics',fold),('development_metrics',dev),('selection_diagnostics',diagnostics),('per_class',perclass),('subset_metrics',subset),('domain_metrics',domain)]:pd.DataFrame(records).to_csv(OUT/f'{name}.csv',index=False)
    pd.DataFrame(fold).groupby(['family','seed','target']).macro_f1.agg(['mean','std']).to_csv(OUT/'fold_mean_f1.csv')
    contrasts=[]
    for left,right in [('Wh','Wh_both'),('Wh','Wh_schema'),('Wh','Wh_revision'),('Wh_counts','Wh_both'),('Wh_capacity','Wh_both')]:
        for a in [.1,.2]:
            arrays={k:[] for k in [left,right]};expected=None
            for seed in [467,468,469]:
                for family in [left,right]:
                    groups,stats=statistics(pooled[family,seed],a)
                    if expected is None:expected=groups
                    assert groups==expected;arrays[family].append(stats)
            result=bootstrap(np.stack(arrays[left],1),np.stack(arrays[right],1),expected,2000,947)
            contrasts.append({'contrast':right+' minus '+left,'target':a,'primary':left=='Wh' and right=='Wh_both',**result})
    write_json(OUT/'paired_intervals.json',contrasts);event('analysis','complete',predeclared_contrasts=5,seeds_averaged_as_metrics=True)

if __name__=='__main__':analyze()
