"""Fixed development screens and prospective promotion; never use outer scores."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from agent_error.io import write_json, sha256
from .common import OUT, CONFIG, event, hashes
from .runs import Experiment, base_config, run_id

def extension_config(family, seed=467, *, features=None, objective=None, weight=None, lr=None):
    c=base_config(family,seed,lr if lr is not None else (.001 if family=='Wg' else .0003))
    suffix='rel' if features=='relations' else 'nonrel' if features else ''
    if objective:suffix+=('_' if suffix else '')+objective+f'w{weight:g}'
    method=family+'_'+suffix
    c.update(extension=True,features=features,objective=objective,method=method,
        auxiliary_weight=float(weight) if objective=='T1' else 0.,boundary_beta=float(weight) if objective=='T2' else 0.)
    c['name']=method+f'_lr{c["learning_rate"]:g}'
    return c

def screen_configs():
    result=[]
    for family in ['E3','Wg']:
        result += [extension_config(family,features=f) for f in ['nonrelational','relations']]
        result += [extension_config(family,objective='T1',weight=w) for w in CONFIG['transition_lambda']]
        result += [extension_config(family,objective='T2',weight=w) for w in CONFIG['boundary_beta']]
    return result

def screen(exp):
    assert len(list((OUT/'choices').glob('outer*__*_s*.json')))>=27,'Matched baselines first'
    assert (OUT/'extension_sanity.json').exists(),'Training-only sanity checks first'
    file=OUT/'extension_screen_manifest.json'
    value={'configs':screen_configs(),'source_hashes':hashes(),
        'relation_rules_sha256':sha256(OUT/'relation_rules_manifest.json'),
        'selection':'existing development macro-F1 only; seed 467; fixed common learning rate',
        'outer_outcomes_used':False,'original_test_used':False}
    if file.exists():assert json.loads(file.read_text())['configs']==value['configs']
    else:write_json(file,value);event('extension_screen','frozen',manifest_sha256=sha256(file))
    for c in value['configs']:exp.candidate(c,'screen')
    event('extension_screen','complete',n=len(value['configs']))

def promote():
    path=OUT/'promotion_manifest.json'
    if path.exists():return json.loads(path.read_text())
    runs=[json.loads((OUT/'runs'/run_id(c,'screen')/'complete.json').read_text()) for c in screen_configs()]
    best=lambda rows:sorted(rows,key=lambda r:(-r['selection_macro_f1'],r['run_id']))[0]
    rel=best([r for r in runs if r['config']['features']=='relations'])
    objective=best([r for r in runs if r['config']['objective']])
    base={f:json.loads((OUT/'runs'/run_id(base_config(f,467,.001 if f=='Wg' else .0003),'screen')/'complete.json').read_text()) for f in ['Wg','E3']}
    control=next(r for r in runs if r['config']['family']==rel['config']['family'] and r['config']['features']=='nonrelational')
    combination=(rel['config']['family']==objective['config']['family'] and
        rel['selection_macro_f1']-base[rel['config']['family']]['selection_macro_f1']>=.01 and
        objective['selection_macro_f1']-base[objective['config']['family']]['selection_macro_f1']>=.01 and
        rel['selection_macro_f1']-control['selection_macro_f1']>=.005)
    promoted=[rel['config'],control['config'],objective['config']]
    if combination:
        oc=objective['config'];promoted.append(extension_config(oc['family'],features='relations',objective=oc['objective'],weight=oc['auxiliary_weight'] or oc['boundary_beta']))
    result={'promoted_configs':promoted,'relation_run':rel['run_id'],'matched_nonrelational_run':control['run_id'],
        'objective_run':objective['run_id'],'combination_eligible':combination,'combination_rule':CONFIG['combination_eligibility'],
        'selection_records':[{k:r[k] for k in ['run_id','selection_macro_f1','config']} for r in runs],
        'base_development_scores':{f:r['selection_macro_f1'] for f,r in base.items()},'source_hashes':hashes(),
        'original_test_used':False,'outer_results_used_for_promotion':False,
        'rule':'Highest development macro-F1 within each hypothesis family; negative outcomes retained. Nonrelational control is mandatory for promoted relations.'}
    write_json(path,result);event('promotion','frozen',manifest_sha256=sha256(path),methods=[c['method'] for c in promoted])
    if not combination:event('combined_model','not_run',reason='Predeclared development eligibility criterion not satisfied')
    return result

def nested(exp):
    frozen=promote()
    for fold in [1,2,3]:
        for seed in CONFIG['seeds']:
            for original in frozen['promoted_configs']:
                rates=CONFIG['attention_learning_rates'] if original['family']=='Wg' else [CONFIG['gru_learning_rate']]
                configs=[]
                for rate in rates:
                    c=dict(original,seed=seed,learning_rate=rate);c['name']=c['method']+f'_lr{rate:g}';configs.append(c)
                exp.select(original['method'],configs,f'outer{fold}',seed)
    event('promoted_nested','complete',methods=[c['method'] for c in frozen['promoted_configs']],seeds=CONFIG['seeds'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['screen','promote','nested']);parser.add_argument('--device',default='cuda');a=parser.parse_args()
    if a.command=='promote':print(json.dumps(promote(),indent=2));return
    exp=Experiment(a.device)
    if a.command=='screen':screen(exp)
    else:nested(exp)

if __name__=='__main__':main()
