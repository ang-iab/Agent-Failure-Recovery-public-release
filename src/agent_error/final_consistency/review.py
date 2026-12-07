"""Two source-backed review packages; never reads or fills new human judgments."""
from __future__ import annotations
import argparse,html,json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import write_json,sha256
from agent_error.data import trajectory_id,assistant_results
from agent_error.evidence.common import authorized_rows
from .common import OUT,ScopedData,event,once

FIELDS=['enough_allowed_evidence','observable_mismatch_or_progress','association_or_schema_supported',
        'supporting_source_spans','uncertainty_and_notes']

def records():
    fm=json.loads((OUT/'feature_manifest.json').read_text())
    return {r['example_id']:r for r in map(json.loads,(Path(fm['root'])/'provenance.jsonl').open())}

def context(examples,full_history=False):
    bytraj={}
    for e in examples:bytraj.setdefault(e['trajectory_id'],[]).append(e)
    output={}
    for raw in authorized_rows(examples):
        for e in bytraj[trajectory_id(raw)]:
            history=e['history_message_indices']
            if full_history:
                history=[]
                for i,m in enumerate(raw['messages'][:e['message_index']]):
                    if m['role']=='assistant':history.extend([i]+assistant_results(raw['messages'],i))
            allowed=sorted(set(e['instruction_message_indices']+history+[e['message_index']]+e['tool_message_indices']))
            assert max(allowed)<=e['prediction_end_index']
            output[e['example_id']]={'current_action_message':e['message_index'],'immediate_tool_messages':e['tool_message_indices'],
                'instruction_messages':e['instruction_message_indices'],'prediction_endpoint':e['prediction_end_index'],
                'messages':[{'source_message':i,**{k:v for k,v in raw['messages'][i].items() if k in ['role','content','tool_calls','tool_call_id','name']}} for i in allowed]}
    return output

def emit(kind,items,manifest):
    dest=OUT/'reviews'/kind;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'examples.json').exists():raise FileExistsError('Immutable review already generated')
    for r in items:r['human_judgment']={'status':'pending',**{k:'' for k in FIELDS}}
    once(dest/'examples.json',items);manifest.update(examples=len(items),components=len({r['component'] for r in items}),
        domains=pd.Series([r['domain'] for r in items]).value_counts().to_dict(),human_completed=0,
        sample_is_not_prevalence_estimate=True,examples_sha256=sha256(dest/'examples.json'))
    once(dest/'manifest.json',manifest)
    intro=('Inspect source messages before revealing the extractor or predictions. Labels describe annotations, not verified causal failures. '
           'Fields start empty; no assistant observation is a human judgment. Save a JSON export when finished. '
           'Completed, pending and skipped entries remain distinguishable. This page runs locally and sends no data.')
    cards=[]
    for i,r in enumerate(items,1):
        sources=''.join('<details><summary>Message '+str(m['source_message'])+' · '+html.escape(m['role'])+'</summary><pre>'+html.escape(json.dumps(m,indent=2,ensure_ascii=False))+'</pre></details>' for m in r['allowed_context']['messages'])
        reveal={k:v for k,v in r.items() if k not in ['allowed_context','human_judgment']}
        inputs='<label>Status <select data-key="status"><option>pending</option><option>completed</option><option>skipped</option></select></label>'
        for k in FIELDS:
            if k in FIELDS[:3]:field='<select data-key="'+k+'"><option value=""></option><option>yes</option><option>no</option><option>unclear</option><option>not applicable</option></select>'
            else:field='<textarea data-key="'+k+'" rows="3"></textarea>'
            inputs+='<label>'+html.escape(k.replace('_',' '))+field+'</label>'
        cards.append('<article data-id="'+html.escape(r['example_id'],quote=True)+'"><h2>'+str(i)+'. '+html.escape(r['example_id'])+'</h2><p>'+html.escape(r['sample_type'])+' · '+html.escape(r['domain'])+'</p><p>Current action: message '+str(r['allowed_context']['current_action_message'])+'; immediate results: '+str(r['allowed_context']['immediate_tool_messages'])+'</p>'+sources+'<details><summary>Reveal automated extraction / model comparison (not a human judgment)</summary><pre>'+html.escape(json.dumps(reveal,indent=2,ensure_ascii=False))+'</pre></details>'+inputs+'</article>')
    payload=json.dumps({'kind':kind,'manifest':manifest,'entries':[{'example_id':r['example_id'],'human_judgment':r['human_judgment']} for r in items]},ensure_ascii=False).replace('<','\\u003c')
    js="""
const data=JSON.parse(document.getElementById('data').textContent);
const key='AFR-final-'+data.kind+'-'+data.manifest.examples_sha256;
let saved={};try{saved=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
document.querySelectorAll('article').forEach(a=>{const id=a.dataset.id;
a.querySelectorAll('[data-key]').forEach(x=>{x.value=(saved[id]||{})[x.dataset.key]||x.value;
x.addEventListener('input',()=>{saved[id]=saved[id]||{};saved[id][x.dataset.key]=x.value;localStorage.setItem(key,JSON.stringify(saved));});});});
document.getElementById('download').onclick=()=>{data.exported_at=new Date().toISOString();
data.entries.forEach(e=>{const a=[...document.querySelectorAll('article')].find(x=>x.dataset.id===e.example_id);
a.querySelectorAll('[data-key]').forEach(x=>e.human_judgment[x.dataset.key]=x.value);});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
a.download='final_'+data.kind+'_judgments.json';a.click();URL.revokeObjectURL(a.href);};
"""
    page='<!doctype html><meta charset="utf-8"><title>AFR final '+kind+' review</title><style>body{font:16px/1.5 system-ui;max-width:1000px;margin:30px auto;padding:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f5f6;padding:12px;max-height:520px;overflow:auto}article{border-top:2px solid #345;padding:20px 0}label{display:block;margin:14px 0}textarea{display:block;width:95%}select{margin-left:12px}summary{cursor:pointer;padding:5px}button{padding:12px;position:sticky;top:10px;background:#def}</style><h1>AFR final '+kind+' review</h1><p>'+intro+'</p><button id="download">Download judgment JSON</button>'+''.join(cards)+'<script id="data" type="application/json">'+payload+'</script><script>'+js+'</script>'
    (dest/'review.html').write_text(page)
    event('review_'+kind,'prepared',examples=len(items),human_completed=0)

def extraction():
    data=ScopedData();_,ex=data.load('screen','fit');lookup={e['example_id']:e for e in ex};recs=records()
    a=pd.DataFrame([{'id':e['example_id'],'component':e['leakage_group_id'],'domain':e['domain'],
        **{k:recs[e['example_id']][k] for k in ['schema_available','schema_violation','revision_available']}} for e in ex])
    used=set();chosen=[];account=[]
    masks=[('schema_violation',a.schema_violation,4),('required_keys_present',a.schema_available & ~a.schema_violation,4),
           ('paired_attempt',a.revision_available,6),('unavailable',~a.schema_available & ~a.revision_available,6)]
    for name,mask,count in masks:
        eligible=a[mask];sample=eligible.sample(frac=1,random_state=2467).drop_duplicates('component')
        if name=='unavailable':sample=pd.concat([sample[sample.domain=='hotpotqa'],sample[sample.domain!='hotpotqa']])
        sample=sample[~sample.component.isin(used)].head(count);used.update(sample.component)
        chosen.extend((row.id,name) for row in sample.itertuples());account.append({'stratum':name,'requested':count,'selected':len(sample),'eligible_steps':len(eligible),'eligible_components':eligible.component.nunique()})
    contexts=context([lookup[eid] for eid,_ in chosen]);items=[]
    for eid,stratum in chosen:
        e=lookup[eid];items.append({'example_id':eid,'task_id':e['task_id'],'component':e['leakage_group_id'],'domain':e['domain'],
            'sample_type':'fixed fitting sample / '+stratum,'allowed_context':contexts[eid],
            'automated_extraction':recs[eid],'assistant_observations':'Pending source assessment; automated extraction is not validated accuracy.'})
    emit('extraction',items,{'seed':2467,'partition':'screen fitting only','strata':account,'sampling':'per-stratum step shuffle then distinct components; unavailable stratum prioritizes uncovered HotpotQA',
        'known_debug_cases_included':False,'validation_status':'specification tests passed; real-data human validation pending'})

def errors():
    data=ScopedData();_,ex=data.load('screen','selection');lookup={e['example_id']:e for e in ex};recs=records()
    choices=json.loads((OUT/'selection_manifest.json').read_text())['choices'];done=json.loads((OUT/'outer_complete.json').read_text())
    selected={c['family']:c for c in choices if c['plan']=='screen' and c['seed']==467 and c['family'] in ['Wh','Wh_both']}
    frames={k:pd.read_csv(done['development_predictions'][c['candidate_id']],float_precision='round_trip').set_index('example_id') for k,c in selected.items()}
    baseline,new=frames['Wh'],frames['Wh_both'];assert baseline.index.equals(new.index)
    prior=json.loads(Path('results/midterm_review_integration/joined_judgments_verbatim.json').read_text())
    old={r['example_id'] for r in prior if r['status']=='complete'}
    a=new.copy();a['baseline_prediction']=baseline.prediction;a['old_reviewed']=a.index.isin(old)
    wrong=a.prediction!=a.label;bw=a.baseline_prediction!=a.label
    masks=[('random_final_model_errors',wrong,12),('corrected_relative_to_Wh',~wrong & bw,3),('newly_wrong_relative_to_Wh',wrong & ~bw,3)]
    chosen=[];used_ids=set();used_components=set();account=[]
    for name,mask,count in masks:
        eligible=a[mask & ~a.old_reviewed];shuffled=eligible.sample(frac=1,random_state=2467)
        distinct=shuffled[~shuffled.leakage_group_id.isin(used_components)].drop_duplicates('leakage_group_id')
        chosen_rows=[]
        for eid,r in pd.concat([distinct,shuffled]).iterrows():
            if eid not in used_ids and len(chosen_rows)<count:
                chosen_rows.append(eid);used_ids.add(eid);used_components.add(r.leakage_group_id)
        chosen.extend((eid,name) for eid in chosen_rows);account.append({'stratum':name,'requested':count,'selected':len(chosen_rows),'eligible_new_examples':len(eligible),'eligible_components':eligible.leakage_group_id.nunique()})
    contexts=context([lookup[eid] for eid,_ in chosen],full_history=True);items=[]
    for eid,name in chosen:
        e=lookup[eid];models={}
        for family in ['Wh','Wh_both']:
            r=frames[family].loc[eid];c=selected[family];models[family]={'prediction':int(r.prediction),'probabilities':{str(k):float(r[f'prob_{k}']) for k in [-1,0,1]},
                'checkpoint':c['checkpoint'],'checkpoint_sha256':c['checkpoint_sha256'],'candidate_id':c['candidate_id'],'selection_macro_f1':c['macro_f1']}
        items.append({'example_id':eid,'task_id':e['task_id'],'component':e['leakage_group_id'],'domain':e['domain'],'sample_type':name,
            'allowed_context':contexts[eid],'reveal':{'supplied_label':e['label'],'label_mapping':{'-1':'incorrect/harmful','0':'neutral/exploratory','1':'correct/helpful'},'models':models},
            'automated_extraction':recs[eid],'assistant_observations':None})
    emit('final_model',items,{'seed':2467,'training_seed':467,'partition':'original development; used for LR/checkpoint selection, never fitting',
        'strata':account,'old_completed_review_ids_excluded':sorted(old),'selected_models':selected,
        'sampling':'fixed shuffle within each stratum, preferring distinct components; 12 random errors followed by 3 corrected and 3 regressions; targeted strata not a prevalence sample',
        'human_review_status':'pending; no judgments imported or inferred'})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['extraction','errors']);a=p.parse_args();{'extraction':extraction,'errors':errors}[a.kind]()
