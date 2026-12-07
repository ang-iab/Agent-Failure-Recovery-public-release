"""Source-backed audit and separate blank review; no labels or classifier fitting."""
from __future__ import annotations
import html,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.data import trajectory_id
from agent_error.evidence.guard import load_examples
from agent_error.evidence.common import authorized_rows
from agent_error.io import sha256,write_json,write_jsonl
from .common import OUT,ART,CFG,event,once
from .relations_v2 import EventExtractor,RULES,compare

# Known engineering case, explicitly not an independent validation example.
DEBUG_IDS=['tau2_airline:6:0:17']
HUMAN_FIELDS=['entity_and_event_identity_correct','values_and_source_roles_faithful','temporally_and_semantically_comparable','proposed_judgment_supported','supporting_source_spans','notes']

def audit():
    root=ART/'relations_v2';root.mkdir(parents=True,exist_ok=True)
    signature={'rules':RULES,'source_sha256':sha256(Path('src/agent_error/monitoring/relations_v2.py')),
        'bounded_parser_sha256':sha256(Path('src/agent_error/episodes/relations.py')),'use':'audit only; no classifier features','human_validation':'pending'}
    manifest=OUT/'extractor_v2_manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==signature
    else:once(manifest,signature)
    output=root/'records.jsonl'
    if output.exists():raise FileExistsError('Preserve completed extractor audit; use a new version for changes')
    ex=load_examples('train')+load_examples('dev')
    # Targets are not used by extractor or review sampling.
    for e in ex:e.pop('label',None)
    bytraj=defaultdict(list)
    for e in ex:bytraj[e['trajectory_id']].append(e)
    old=pd.read_csv('results/episode_relations/relation_coverage_examples.csv').set_index('example_id')
    summaries=[];start=time.perf_counter()
    with output.open('w') as f:
        for raw in authorized_rows(ex):
            tid=trajectory_id(raw);extractor=EventExtractor(namespace=raw['data_source'])
            for e in sorted(bytraj[tid],key=lambda x:x['step_index']):
                r=extractor.step(raw['messages'],e['message_index'],e['tool_message_indices'],e['instruction_message_indices'],e['step_index'])
                original=old.loc[e['example_id']]
                v1conflict=sum(original[k] for k in ['argument_result_value_conflict','claim_conflict','simultaneous_conflict'])
                v1match=sum(original[k] for k in ['argument_result_value_match','claim_match','argument_result_id_match'])
                row={'example_id':e['example_id'],'domain':e['domain'],'component':e['leakage_group_id'],'split':e['split'],
                    'record_count':len(r['records']),'comparisons':len(r['comparisons']),**r['counts'],'truncated':r['truncated'],
                    'comparison_cap_reached':r['comparison_cap_reached'],'unresolved':r['unresolved'],
                    'explicit_event_records':sum(x['event_identity_established'] for x in r['records']),
                    'v1_value_conflict_count':v1conflict,'v1_match_count':v1match,
                    'changed_value_conflict_flag':bool(v1conflict>0)!=bool(r['counts']['conflict']>0)}
                summaries.append(row);f.write(json.dumps(dict(row,extraction=r),ensure_ascii=False)+'\n')
    frame=pd.DataFrame(summaries);frame.to_csv(OUT/'extractor_v2_examples.csv',index=False)
    coverage=[]
    for domain,g in frame.groupby('domain'):
        coverage.append(dict(domain=domain,steps=len(g),components=g.component.nunique(),record_steps=int((g.record_count>0).sum()),
            comparison_steps=int((g.comparisons>0).sum()),match_steps=int((g['match']>0).sum()),conflict_steps=int((g.conflict>0).sum()),
            unknown_steps=int((g.unknown>0).sum()),explicit_event_steps=int((g.explicit_event_records>0).sum()),
            capped_steps=int(g.truncated.sum()),comparison_cap_steps=int(g.comparison_cap_reached.sum()),
            changed_value_conflict_steps=int(g.changed_value_conflict_flag.sum()),v1_value_conflict_steps=int((g.v1_value_conflict_count>0).sum())))
    pd.DataFrame(coverage).to_csv(OUT/'extractor_v2_coverage.csv',index=False)
    once(OUT/'extractor_v2_audit.json',{'records_sha256':sha256(output),'n':len(frame),'seconds':time.perf_counter()-start,
        'v1_scope':'Bound value/claim/simultaneous conflicts only; v1 schema diagnostics intentionally excluded from this comparison.',
        'v2_scope':'Conservative event/value proposals and identity-token agreement; not a drop-in feature replacement.',
        'human_accuracy_validated':False,'classifier_use':False,'known_debugging_ids':DEBUG_IDS})
    event('extractor_v2','audit_complete',steps=len(frame),seconds=time.perf_counter()-start)

def review():
    destination=OUT/'extraction_review';assert not destination.exists(),'Never overwrite review packages'
    destination.mkdir();rng=np.random.default_rng(CFG['review_seed']);pools=defaultdict(list);debug=[]
    metadata=pd.read_csv(OUT/'extractor_v2_examples.csv')
    debug_components=set(metadata[metadata.example_id.isin(DEBUG_IDS)].component)
    with (ART/'relations_v2/records.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['example_id'] in DEBUG_IDS:
                amounts=[z for z in r['extraction']['records'] if z['source_role']=='observation' and z['field'].split('.')[-1]=='amount']
                for a,b in zip(amounts,amounts[1:]):
                    if a['entity_id'] and a['entity_id']==b['entity_id']:
                        debug.append(dict(example_id=r['example_id'],domain=r['domain'],component=r['component'],split=r['split'],comparison_index='debug occurrence comparison',proposal=compare(a,b)))
            for j,c in enumerate(r['extraction']['comparisons']):
                item={k:r[k] for k in ['example_id','domain','component','split']};item.update(comparison_index=j,proposal=c)
                if r['component'] in debug_components:continue
                if r['split']=='dev':pools[c['judgment']].append(item)
    chosen=[];components=set();counts={};shortages={}
    for kind in ['conflict','match','unknown']:
        candidates=pools[kind];order=rng.permutation(len(candidates));take=[]
        for i in order:
            x=candidates[i]
            if x['component'] in components:continue
            take.append(x);components.add(x['component'])
            if len(take)==8:break
        chosen.extend(take);counts[kind]=len(take);shortages[kind]=8-len(take)
    # Fill quota from available kinds, still prefer unused components, never invent strata.
    extras=[x for k in ['unknown','match'] for x in pools[k]]
    for i in rng.permutation(len(extras)):
        if len(chosen)>=24:break
        x=extras[i]
        if x['component'] not in components:chosen.append(x);components.add(x['component'])
    # If fewer than24 independent components support any comparisons, permit a second
    # case from a different trajectory in an existing component and disclose the count.
    used_ids={x['example_id'] for x in chosen}
    for i in rng.permutation(len(extras)):
        if len(chosen)>=24:break
        x=extras[i]
        if x['example_id'] not in used_ids:chosen.append(x);used_ids.add(x['example_id'])
    debugging=[]
    # One representative non-identity comparison for each known debugging example.
    for eid in DEBUG_IDS:
        candidates=[x for x in debug if x['example_id']==eid and not x['proposal']['right']['identity_field']]
        if candidates:debugging.append(candidates[0])
    wanted={x['example_id'] for x in chosen+debugging}
    ex=load_examples('train')+load_examples('dev');lookup={e['example_id']:e for e in ex if e['example_id'] in wanted}
    trajex=defaultdict(list)
    for e in ex:trajex[e['trajectory_id']].append(e)
    contexts={}
    for raw in authorized_rows(list(lookup.values())):
        tid=trajectory_id(raw)
        for e in [v for v in lookup.values() if v['trajectory_id']==tid]:
            allowed=set(e['instruction_message_indices'])
            for prev in trajex[tid]:
                if prev['step_index']<=e['step_index']:allowed.update([prev['message_index']]+prev['tool_message_indices'])
            contexts[e['example_id']]={mi:raw['messages'][mi] for mi in sorted(allowed)}
    records=[]
    for j,x in enumerate(chosen+debugging):
        snippets=[]
        for side in ['left','right']:
            r=x['proposal'][side];msg=contexts[x['example_id']][r['source_message']]
            text=msg.get('content','');span=r['source_span'];snippet=text[span[0]:span[1]] if span else json.dumps(msg,ensure_ascii=False)
            snippets.append({'side':side,'source_message':r['source_message'],'source_path':r['source_path'],'source_span':span,'original_role':msg['role'],'text':snippet})
        records.append(dict(x,review_id=f'relation-v2-{j+1:02d}',sample_type='known debugging case; non-blind' if j>=len(chosen) else 'new stratified development relation judgment',
            source_snippets=snippets,allowed_context=contexts[x['example_id']],human_judgment={k:None for k in HUMAN_FIELDS},
            assistant_observation='Extractor proposal only. Identity agreement does not establish event identity; the supporting linkage and temporal scope require your review.'))
    write_jsonl(destination/'cases.jsonl',records)
    write_json(destination/'manifest.json',{'seed':CFG['review_seed'],'n_new':len(chosen),'n_debug':len(debugging),
        'new_components':len({r['component'] for r in chosen}),'excluded_debug_components':sorted(debug_components),'initial_8_each_stratum_counts':counts,'stratum_shortages':shortages,
        'final_strata':dict(pd.Series([r['proposal']['judgment'] for r in chosen]).value_counts().items()),
        'domains':dict(pd.Series([r['domain'] for r in chosen]).value_counts().items()),
        'human_fields_completed':0,'accuracy_validation':'pending','sampling':'Development only, distinct components preferred then distinct examples; not prevalence or validated accuracy. Debug case separate.',
        'cases_sha256':sha256(destination/'cases.jsonl')})
    render(destination,records)
    event('extractor_review','exported',new=len(chosen),debug=len(debugging),human_fields_filled=0)

def render(dest,records):
    esc=lambda x:html.escape(str(x));sections=[]
    for r in records:
        sources=''.join(f'<h3>{esc(s["side"])} source: message {s["source_message"]}, {esc(s["original_role"])}</h3><p>{esc(s["source_path"])}; span {esc(s["source_span"])}</p><pre>{esc(s["text"])}</pre>' for s in r['source_snippets'])
        fields=''.join(f'<label>{esc(k.replace("_"," "))}<textarea data-field="{k}"></textarea></label>' for k in HUMAN_FIELDS)
        sections.append(f'<article data-id="{r["review_id"]}"><h2>{r["review_id"]}: {esc(r["example_id"])}</h2><p>{esc(r["sample_type"])}; {esc(r["domain"])}, component {esc(r["component"])}</p>{sources}<details><summary>Full allowed prefix context</summary><pre>{esc(json.dumps(r["allowed_context"],indent=2,ensure_ascii=False))}</pre></details><fieldset><legend>Your review — empty</legend>{fields}</fieldset><details><summary>Reveal extractor proposal</summary><pre>{esc(json.dumps(r["proposal"],indent=2,ensure_ascii=False))}</pre></details><details><summary>Reveal assistant comments (not human validation)</summary><p>{esc(r["assistant_observation"])}</p></details></article>')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Event-aware extraction review</title><style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:30rem;overflow:auto;background:#f4f6f8;padding:1rem}article{border-top:3px solid #567;margin:3rem 0}textarea{display:block;width:95%;min-height:3rem}label{display:block;margin:1rem 0}summary,button{cursor:pointer;padding:.6rem}</style><h1>Separate event-aware extraction review</h1><p>Read the original sources before revealing proposals. This audit is separate from the ongoing step-label review. No labels or classifier predictions appear here. Coverage and proposal counts are not accuracy. Known debugging material appears separately at the end.</p><p>Open this self-contained file locally. Entries stay in browser storage when available; use Export to keep a portable copy. No network requests.</p><button id="export">Export extraction judgments</button>'''+''.join(sections)+'''
<script>const key='afr-event-extractor-v2-review';let saved={};try{saved=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
function entries(){return Array.from(document.querySelectorAll('article')).map(a=>({review_id:a.dataset.id,human_judgment:Object.fromEntries(Array.from(a.querySelectorAll('[data-field]')).map(f=>[f.dataset.field,f.value||null]))}))}
document.querySelectorAll('article').forEach(a=>a.querySelectorAll('[data-field]').forEach(f=>{f.value=saved[a.dataset.id]?.[f.dataset.field]||'';f.addEventListener('input',()=>{try{localStorage.setItem(key,JSON.stringify(Object.fromEntries(entries().map(r=>[r.review_id,r.human_judgment]))))}catch(e){}})}));
document.getElementById('export').onclick=()=>{const b=new Blob([JSON.stringify({kind:'human extraction review; not automatically ingested',records:entries()},null,2)],{type:'application/json'});let a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='personal_extractor_v2_review.json';a.click();URL.revokeObjectURL(a.href)};</script></html>'''
    (dest/'review.html').write_text(page)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['audit','review']);a=p.parse_args()
    {'audit':audit,'review':review}[a.command]()
