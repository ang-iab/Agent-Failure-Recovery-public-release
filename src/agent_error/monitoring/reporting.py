"""Render measured comparison tables and supplemental records, preserving authors."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import write_json
from .common import OUT

def render():
    s=pd.read_csv(OUT/'pooled_summary.csv');rows=[]
    def cell(r,name,percent=False):
        mean=r[name+'_mean']*(100 if percent else 1);sd=r[name+'_sd']*(100 if percent else 1)
        fmt='.1f' if percent else '.3f'
        return f'${mean:{fmt}}'+(f'\\pm{sd:{fmt}}' if pd.notna(sd) else '')+'$'
    for family in ['L1','GRU','Wh']:
        for selector in ['F','M']:
            r=s[(s.family==family)&(s.selector==selector)&(s.target==.1)].iloc[0]
            rows.append(' & '.join([family,selector,cell(r,'macro_f1'),cell(r,'episode_detection_within_1',True),
                cell(r,'episode_detection_rate',True),cell(r,'clean_trajectory_far',True),cell(r,'exit_false_alarm_rate',True)])+r' \\')
    table=r'''\begin{table*}[t]
\centering
\caption{New common-bank comparison on original-training outer folds, at the nominal 10\% C-calibration target. F selects macro-F1; M selects onset-or-next-step detection on S. Metrics pool three folds separately per neural seed, then report mean $\pm$ sample SD (three seeds). L1 is one deterministic reference. All 563 annotation episodes, including misses, enter detection denominators; clean FAR uses 268 clean trajectories and exits use 248 observed boundaries. These are reused-fold results, not test scores or archived early-stopped baselines.}
\label{tab:monitoring-main}
\begin{tabular}{llrrrrr}\toprule
Model & Rule & Macro-F1 & Timely (\%) & Any episode (\%) & Clean FAR (\%) & Exit flags (\%) \\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\end{table*}
'''
    Path('report/tables/monitoring_main_float.tex').write_text(table)
    main=Path('report/main.tex');text=main.read_text().replace('tables/episode_main_float','tables/monitoring_main_float');main.write_text(text)
    perclass=[]
    for p in (OUT/'pooled').glob('*_metrics.json'):
        r=json.loads(p.read_text());name=p.name.removesuffix('_metrics.json')
        for domain,m in r['classification'].items():
            for label,v in m['per_class'].items():perclass.append(dict(model=name,domain=domain,label=label,**v))
    pd.DataFrame(perclass).to_csv(OUT/'per_class_metrics.csv',index=False)
    banks=json.loads((OUT/'candidate_bank_manifest.json').read_text())['banks'];cost=[]
    for b in banks:
        c=b['candidates'][0];cost.append({k:b[k] for k in ['bank_id','epochs_run','training_and_selection_seconds','peak_gpu_bytes','process_max_rss_kib']}|{'family':c['family'],'parameters':c['parameters']})
    pd.DataFrame(cost).to_csv(OUT/'bank_costs.csv',index=False)
    influence=[]
    for p in (OUT/'stability').glob('*/target_*.json'):
        r=json.loads(p.read_text());main_tau=r['main_calibration_unchanged']['threshold']
        for x in r['loco']:
            tau=x['calibration']['threshold']
            influence.append({'candidate_id':p.parent.name,'target':r['target'],'omitted_component':x['held_component'],
                'main_threshold':main_tau,'loco_threshold':tau,'threshold_change':tau-main_tau if tau is not None else None,
                'remaining_clean_trajectories':x['calibration']['n_clean'],'remaining_clean_components':x['calibration']['n_clean_groups'],
                **(x['counts'] or {})})
    pd.DataFrame(influence).to_csv(OUT/'calibration_group_influence.csv',index=False)
    write_json(OUT/'cost_summary.json',{'bank_seconds':sum(x['training_and_selection_seconds'] for x in banks),'primary_fits':len(banks),
        'candidate_checkpoints':sum(len(b['candidates']) for b in banks),
        'note':'Bank cost includes fitting, S prediction/selection metrics and serialization; excludes global data/cache loading. GPU peaks include resident memory even during CPU L1 fitting. Encoder costs separate; no end-to-end efficiency claim.'})

if __name__=='__main__':render()
