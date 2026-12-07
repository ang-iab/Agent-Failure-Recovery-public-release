"""Stratified development observability package, with unfilled personal judgments."""
from __future__ import annotations
import html
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from agent_error.history_analysis import transition_categories
from agent_error.io import write_json,write_jsonl,sha256
from .common import OUT,ART,CONFIG,dataset,event
from .runs import base_config,run_id

FIELDS={
    'enough_allowed_evidence':['yes','no','unclear'],
    'observable_task_action_evidence_mismatch':['yes','no','unclear'],
    'supplied_label_assessability':['locally assessable','possibly propagated','unresolved']}

def build():
    ex,_,n=dataset();dev=ex[n:];lookup={e['example_id']:e for e in ex};rng=np.random.default_rng(CONFIG['review_seed'])
    promotion=json.loads((OUT/'promotion_manifest.json').read_text());runs={}
    for family in ['Wh','Wg','E3']:
        c=base_config(family,467,.001 if family!='E3' else .0003);runs[family]=run_id(c,'screen')
    for k in ['relation_run','objective_run']:
        rid=promotion[k];r=json.loads((OUT/'runs'/rid/'config.json').read_text());runs[r['method']]=rid
    predictions={}
    for name,rid in runs.items():
        f=pd.read_csv(OUT/'runs'/rid/'selection_predictions.csv',float_precision='round_trip').set_index('example_id')
        assert set(f.index)=={e['example_id'] for e in dev};predictions[name]=f
    old=json.loads((OUT.parent/'evidence_selection/manual_review.json').read_text())['records']
    prior_ids={r['example_id'] for r in old}
    categories=transition_categories(dev);chosen=[];used_tasks=set();selection=[]
    for domain in sorted({e['domain'] for e in dev}):
        pool=[i for i,e in enumerate(dev) if e['domain']==domain and e['example_id'] not in prior_ids]
        for stratum in ['onset','exit','onset','exit','correct','misclassified']:
            def fits(i):
                e=dev[i]
                if stratum in ['onset','exit']:return categories[i]==stratum
                correct=predictions['Wg'].loc[e['example_id'],'prediction']==e['label']
                return correct if stratum=='correct' else not correct
            exact=[i for i in pool if i not in chosen and fits(i)]
            available=[i for i in exact if dev[i]['task_id'] not in used_tasks]
            # Prefer task diversity; if a stratum is scarce, relax that condition,
            # then record any stratum fallback rather than pretending it was met.
            available=available or exact or [i for i in pool if i not in chosen and dev[i]['task_id'] not in used_tasks] or [i for i in pool if i not in chosen]
            i=int(rng.choice(available));chosen.append(i);used_tasks.add(dev[i]['task_id'])
            selection.append({'example_id':dev[i]['example_id'],'requested_stratum':stratum,'actual_transition':categories[i],
                'stratum_satisfied':bool(fits(i)),'wg_correct':bool(predictions['Wg'].loc[dev[i]['example_id'],'prediction']==dev[i]['label'])})
    assert len(chosen)==len(set(chosen))==24
    disputed=['bfcl_multi_turn_base:19:4:16','bfcl_multi_turn_base:24:1:19','tau2_retail:19:1:15']
    assert all(i in lookup and lookup[i]['split']=='dev' for i in disputed)
    ids=[dev[i]['example_id'] for i in chosen]+disputed;support={}
    with (ART/'relations/support_records.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['example_id'] in ids:support[r['example_id']]=r
    trajectories=defaultdict(list)
    for e in dev:trajectories[e['trajectory_id']].append(e)
    records=[]
    for eid in ids:
        e=lookup[eid];history=sorted([r for r in trajectories[e['trajectory_id']] if r['step_index']<e['step_index']],key=lambda r:r['step_index'])
        prediction={m:{'label':int(f.loc[eid,'prediction']),'probabilities':{str(y):float(f.loc[eid,f'prob_{y}']) for y in [-1,0,1]}} for m,f in predictions.items()}
        records.append({'example_id':eid,'task_id':e['task_id'],'trajectory_id':e['trajectory_id'],'component':e['leakage_group_id'],'domain':e['domain'],
            'sample_type':'earlier disputed example (purposive, separate)' if eid in disputed else 'new stratified development sample',
            'blind_inputs':{'visible_instructions_user_prefix':e['task_text'],'instruction_message_indices':e['instruction_message_indices'],
                'preceding_execution':[{'step_index':r['step_index'],'action_message':r['message_index'],'tool_messages':r['tool_message_indices'],
                    'action':r['current_text'],'observations':r['observation_text']} for r in history],
                'current_action':e['current_text'],'action_message':e['message_index'],'immediate_observations':e['observation_text'],
                'tool_messages':e['tool_message_indices'],'visibility_endpoint':e['prediction_end_index']},
            'reveal_after_input_review':{'supplied_label':e['label'],'annotation_transition':categories[next(i for i,r in enumerate(dev) if r['example_id']==eid)],'models_seed467':prediction},
            'personal_judgment':{**{f:None for f in FIELDS},'supporting_source_spans':None,'notes':None},
            'assistant_extraction':{'features':support[eid]['features'],'support':support[eid]['support'],
                'interpretation':'Automated extractor output, not an independent human judgment. Inspect provenance; unknown is not contradiction.'}})
    write_jsonl(OUT/'review_examples.jsonl',records)
    write_json(OUT/'review_manifest.json',{'seed':CONFIG['review_seed'],'n_new':24,'n_earlier_disputed':len(disputed),'selection':selection,
        'prediction_runs':runs,'source_hashes':{rid:sha256(OUT/'runs'/rid/'selection_predictions.csv') for rid in runs.values()},
        'new_tasks':len({dev[i]['task_id'] for i in chosen}),'domains':sorted({dev[i]['domain'] for i in chosen}),
        'human_judgments_completed':0,'independent_human_validation':False,'original_test_used':False,
        'sampling_note':'Stratified and task-diverse; not a prevalence estimate. Earlier disputed examples are separate.'})
    esc=lambda s:html.escape(str(s));sections=[]
    for j,r in enumerate(records):
        b=r['blind_inputs'];fields=[]
        for name,options in FIELDS.items():
            fields.append(f'<label>{esc(name.replace("_"," "))}<select data-field="{name}"><option value="">Unfilled</option>'+''.join(f'<option>{esc(o)}</option>' for o in options)+'</select></label>')
        fields.append('<label>Supporting source message/path/span<textarea data-field="supporting_source_spans"></textarea></label><label>Personal notes<textarea data-field="notes"></textarea></label>')
        history=''.join(f'<details><summary>Earlier step {h["step_index"]}; message {h["action_message"]}, tools {h["tool_messages"]}</summary><pre>{esc(h["action"])}</pre><pre>{esc(h["observations"])}</pre></details>' for h in b['preceding_execution']) or '<p>No earlier execution.</p>'
        sections.append(f'<article data-id="{esc(r["example_id"])}"><h2>{j+1}. {esc(r["example_id"])}</h2><p>{esc(r["sample_type"])}; component {esc(r["component"])}</p>'
            f'<details><summary>Visible instructions/user prefix: messages {b["instruction_message_indices"]}</summary><pre>{esc(b["visible_instructions_user_prefix"])}</pre></details>'+history+
            f'<h3>Current action: message {b["action_message"]}</h3><pre>{esc(b["current_action"])}</pre><h3>Immediate results: messages {b["tool_messages"]}</h3><pre>{esc(b["immediate_observations"])}</pre>'+
            '<fieldset><legend>Your input review (unfilled)</legend>'+''.join(fields)+'</fieldset>'+
            f'<details class="reveal"><summary>Reveal supplied label and model predictions after reviewing allowed inputs</summary><pre>{esc(json.dumps(r["reveal_after_input_review"],indent=2))}</pre></details>'+
            f'<details><summary>Assistant-conducted extraction, with provenance (not human validation)</summary><pre>{esc(json.dumps(r["assistant_extraction"],indent=2))}</pre></details></article>')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Episode observability review</title>
<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:1rem;color:#14202b}article{border-top:3px solid #497989;margin:3rem 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f7;padding:1rem;max-height:36rem;overflow:auto}label{display:block;margin:.8rem 0}select,textarea{display:block;width:95%;font:inherit}textarea{min-height:4rem}summary{cursor:pointer;padding:.5rem}.reveal{border:1px solid #b87842;margin:1rem 0}button{padding:.6rem;font:inherit}</style>
<h1>Development annotation and observability review</h1><p>24 new stratified steps plus three earlier disputed examples, listed separately at the end. Review the allowed prefix before revealing labels. No judgments have been filled in. Neutral is a supplied class, not uncertainty. These annotation transitions are not verified causal errors or recoveries.</p><p>Fields are kept in this browser if local storage is available. Export your entries to save a portable JSON file. This page has no network calls.</p><button id="export">Export personal judgments</button>'''+''.join(sections)+'''
<script>
const key='afr-episode-personal-review-v1';let saved={};try{saved=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
function entries(){return Array.from(document.querySelectorAll('article')).map(a=>({example_id:a.dataset.id,personal_judgment:Object.fromEntries(Array.from(a.querySelectorAll('[data-field]')).map(f=>[f.dataset.field,f.value||null]))}))}
document.querySelectorAll('article').forEach(a=>a.querySelectorAll('[data-field]').forEach(f=>{f.value=saved[a.dataset.id]?.[f.dataset.field]||'';f.addEventListener('input',()=>{try{localStorage.setItem(key,JSON.stringify(Object.fromEntries(entries().map(r=>[r.example_id,r.personal_judgment]))))}catch(e){}})}));
document.getElementById('export').onclick=()=>{const blob=new Blob([JSON.stringify({kind:'personal review entries',records:entries()},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='personal_episode_review.json';a.click();URL.revokeObjectURL(a.href)};
</script></html>'''
    (OUT/'personal_review.html').write_text(page)
    event('review_package','exported',n_new=24,n_disputed=3,human_judgments_completed=0)
    print('Exported 24 new stratified steps and 3 separate disputed examples; personal fields unfilled.')

if __name__=='__main__':build()
