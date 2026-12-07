"""Compact supplementary tables from authorized, already saved predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import write_json
from agent_error.history_analysis import group_bootstrap
from .common import OUT,CONFIG,dataset
from .runs import base_config,run_id

def run():
    ex,_,n=dataset();dev=ex[n:];pred={}
    for model in ['Wh','Wg']:
        pred[model]=[]
        for seed in CONFIG['seeds']:
            f=pd.read_csv(OUT/'runs'/run_id(base_config(model,seed,.001),'screen')/'selection_predictions.csv')
            assert f.example_id.tolist()==[e['example_id'] for e in dev]
            pred[model].append(f.prediction.to_numpy())
    interval=group_bootstrap(dev,pred['Wh'],pred['Wg'],seed=CONFIG['bootstrap_seed'],replicates=CONFIG['bootstrap_replicates'])
    write_json(OUT/'common_rate_development_contrast.json',{'left':'Wh','right':'Wg','learning_rate':.001,'seeds':CONFIG['seeds'],**interval})
    coverage=pd.read_csv(OUT/'relation_coverage_examples.csv');lookup={e['example_id']:e for e in ex}
    coverage['split']=[lookup[i]['split'] for i in coverage.example_id]
    rows=[]
    for (split,domain),f in coverage.groupby(['split','domain']):
        rows.append({'split':split,'domain':domain,'n_steps':len(f),'n_components':f.group.nunique(),
            'applicable':int(f.relation_applicable.sum()),'applicable_fraction':float(f.relation_applicable.mean()),
            'schema_checks':int((f.schema_applicable>0).sum()),'value_or_claim_comparisons':int(((f.argument_result_value_match+f.argument_result_value_conflict+f.claim_match+f.claim_conflict)>0).sum()),
            'truncated':int(f.truncated.sum()),'unresolved':int((f.unresolved_messages>0).sum())})
    pd.DataFrame(rows).to_csv(OUT/'relation_coverage_by_split.csv',index=False)
    rows=[]
    for file in sorted((OUT/'analysis').glob('pooled__*.json')):
        name=file.stem.removeprefix('pooled__');model,seed=name.rsplit('_s',1);r=json.loads(file.read_text())
        for domain,metrics in r['classification'].items():
            for label,values in metrics['per_class'].items():rows.append({'model':model,'seed':int(seed),'domain':domain,'label':int(label),**values})
    pd.DataFrame(rows).to_csv(OUT/'nested_per_class.csv',index=False)
    gates=[]
    for file in sorted((OUT/'analysis').glob('pooled__W*_predictions.csv')):
        f=pd.read_csv(file);name=file.stem.removeprefix('pooled__').removesuffix('_predictions');model,seed=name.rsplit('_s',1)
        g=f.gate.to_numpy();nonempty=g>0
        gates.append({'model':model,'seed':int(seed),'n':len(g),'exact_zero':int((g==0).sum()),'mean_all':float(g.mean()),
            'mean_nonzero':float(g[nonempty].mean()),'median_nonzero':float(np.median(g[nonempty])),
            'p10_nonzero':float(np.quantile(g[nonempty],.1)),'p90_nonzero':float(np.quantile(g[nonempty],.9)),
            'fraction_nonzero_above_095':float(np.mean(g[nonempty]>.95))})
    pd.DataFrame(gates).to_csv(OUT/'gate_summary.csv',index=False)
    old=pd.read_csv(OUT/'fixed_prediction_comparison.csv');transfer=old[old.plan.str.startswith('transfer_')]
    transfer[['model','plan','seed','target','macro_f1','legacy_any_post_onset_miss_rate','strict_erroneous_trajectory_miss',
              'first_episode_miss_rate','episode_detection_rate','episode_onset_recall','clean_trajectory_far','legacy_nonincorrect_only_hits',
              'episodes','error_trajectories','clean_trajectories','components']].to_csv(OUT/'fixed_transfer_comparison.csv',index=False)
    costs=pd.read_csv(OUT/'costs.csv');selection=pd.read_csv(OUT/'nested_selection.csv')
    write_json(OUT/'execution_counts.json',{'candidate_runs':len(costs),'new_fits':int((~costs.training_reused).sum()),
        'exact_previous_fits_reused':int(costs.training_reused.sum()),'selected_outer_runs':len(selection),
        'new_candidate_training_seconds':float(costs.stage_training_seconds.sum()),'new_encoding_runs':0,
        'encoding_note':'Frozen component/chunk caches reused. Classifier timings exclude prior encoding, retrieval construction, and relation extraction; they are not end-to-end deployment latency.',
        'relation_extraction_seconds':json.loads((OUT/'relation_build.json').read_text())['seconds'],
        'reproducibility_fit_reported_separately':True,'original_test_used':False})
    print('Supplementary tables saved; common-rate development Wg−Wh:',interval['difference'],interval['ci95_percentile'])

if __name__=='__main__':run()
