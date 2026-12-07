"""Fixed-subset history sensitivities and assistant-review exports (not new benchmarks)."""
from __future__ import annotations
import argparse,json,html,copy,re
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import read_jsonl,write_json,write_jsonl
from agent_error.data import trajectory_id,render_message
from .common import OUT,ART,dataset,authorized_rows,CONFIG
from .memory import ROOT
from .training import MemoryInputs,predict_head


def exact_source_mask(examples,metadata,sources,shape):
    mask=np.zeros(shape,dtype=bool)
    for i,m in enumerate(metadata):
        for key,start in [('current',0),('history',24)]:
            for j,r in enumerate(m[key],start):
                mask[i,j]=f"{examples[i]['trajectory_id']}@{r['source_message_index']}" in sources
    return mask

def sensitivity(device='cuda'):
    ex,u,n=dataset();manifest=json.loads((OUT/'frozen_shortlist.json').read_text());cfg=next(c for c in manifest['new_shortlist'] if c['family'].startswith('W'))
    ckpt=ART/'models'/f'screen__{cfg["name"]}_s467.pt';data=MemoryInputs(u,device)
    rng=np.random.default_rng(947);chosen=[]
    for d in sorted({e['domain'] for e in ex}):chosen.extend(rng.choice([i for i in range(n,len(ex)) if ex[i]['domain']==d],40,replace=False).tolist())
    chosen.sort();fit=json.loads((OUT/'partitions.json').read_text())['screen']['fit'];baseline,g=predict_head(ckpt,chosen,data=data,device=device)
    variants={};donors={};arr=data.arrays
    for name in ['remove_all','remove_recent_k3','remove_distant_gt3','unrelated_fit_history','shuffle_visible_records','shuffle_content_fixed_ages']:
        a={k:v.copy() for k,v in arr.items()}
        for i in chosen:
            valid=np.flatnonzero(a['ids'][i,24:]>=0)+24
            if name.startswith('remove'):
                mask=np.ones(len(valid),bool) if name=='remove_all' else a['ages'][i,valid]<=3 if name=='remove_recent_k3' else a['ages'][i,valid]>3
                a['ids'][i,valid[mask]]=-1
            elif name=='unrelated_fit_history':
                pool=[j for j in fit if ex[j]['domain']==ex[i]['domain'] and ex[j]['task_id']!=ex[i]['task_id']]
                lengths=(arr['ids'][pool,24:]>=0).sum(1);diff=abs(lengths-len(valid));pool=[j for j,d in zip(pool,diff) if d==diff.min()]
                j=int(rng.choice(pool));donors[ex[i]['example_id']]=ex[j]['example_id']
                for k in a:a[k][i,24:]=arr[k][j,24:]
            elif len(valid):
                perm=rng.permutation(valid)
                for k in (a if name=='shuffle_visible_records' else ['ids','roles']):a[k][i,valid]=arr[k][i,perm]
        p,gate=predict_head(ckpt,chosen,data=data,device=device,override=a)
        variants[name]={'prediction_flip_rate':float(np.mean(p.argmax(1)!=baseline.argmax(1))),'mean_absolute_incorrect_score_change':float(np.mean(abs(p[:,0]-baseline[:,0]))),'mean_signed_incorrect_score_change':float(np.mean(p[:,0]-baseline[:,0])),'mean_gate':float(gate.mean()),'max_probability_change':float(np.max(abs(p-baseline)))}
        pd.DataFrame({'example_id':[ex[i]['example_id'] for i in chosen],'baseline_incorrect_score':baseline[:,0],'modified_incorrect_score':p[:,0],'baseline_prediction':baseline.argmax(1)-1,'modified_prediction':p.argmax(1)-1,'gate':gate}).to_csv(OUT/f'sensitivity_{name}.csv',index=False)
    assert variants['shuffle_visible_records']['max_probability_change']<1e-5,'Permutation of records with their metadata should preserve set attention'
    write_json(OUT/'history_sensitivity.json',{'model':cfg,'seed':947,'examples':[ex[i]['example_id'] for i in chosen],'donors_fitting_only':donors,'n':len(chosen),'variants':variants,'interpretation':'Deletion/substitution/shuffling can change semantics and original labels; score sensitivities, not label-preserving accuracy benchmarks. Full record shuffle is architectural permutation invariance, not evidence of learned temporal order. Ages retain causal temporal information.','static_instruction_repetition':'All W variants exclude q from historical memory; separately trained RPool/QPool controls in screening measure prefix repetition with identical input width.'})
    # Predeclared conservative screen: mask only chunks overlapping flagged retrieved snippets.
    passages=json.loads((OUT/'visible_solution_passages.json').read_text());tok=None
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('artifacts/encoder/all-mpnet-base-v2',local_files_only=True)
    with np.load(ROOT/'tokens.npz') as s:flat=s['ids'];offsets=s['offsets']
    msgmap=json.loads((ROOT/'message_chunks.json').read_text());bad=set();sources=[]
    for r in passages:
        key=f'{r["trajectory_id"]}@{r["message_index"]}'
        if key not in msgmap:continue
        # Coarse, documented sensitivity: exclude all chunks of the tool message containing a hit.
        bad.update(c['chunk_id'] for c in msgmap[key]['chunks']);sources.append(key)
    a={k:v.copy() for k,v in arr.items()};badmask=exact_source_mask(ex,read_jsonl(ROOT/'candidate_provenance.jsonl'),set(sources),a['ids'].shape);a['ids'][badmask]=-1
    ids=list(range(n,len(ex)));p,gate=predict_head(ckpt,ids,data=data,device=device,override=a);base,_=predict_head(ckpt,ids,data=data,device=device)
    from agent_error.evaluation import evaluate
    write_json(OUT/'visible_solution_sensitivity.json',{'rule_file':'screening_rule.json','rule_frozen_before_fitting':True,'variant':'exploratory masking of complete tool-message chunks when narrow snippet rule matches; no retraining; original q/action aggregate path unchanged','message_sources':sorted(set(sources)),'affected_train_examples':int(badmask[:n].any(1).sum()),'affected_dev_examples':int(badmask[n:].any(1).sum()),'removed_candidate_uses_train':int(badmask[:n].sum()),'removed_candidate_uses_dev':int(badmask[n:].sum()),'baseline_dev_macro_f1':evaluate(ex[n:],base.argmax(1)-1)['macro_f1'],'masked_dev_macro_f1':evaluate(ex[n:],p.argmax(1)-1)['macro_f1'],'prediction_flips':int(np.sum(p.argmax(1)!=base.argmax(1))),'interpretation':'Coarse input sensitivity with frozen trained model, not a clean benchmark; normal evidence in matched messages is also omitted. No comprehensive contamination or training-data decontamination claim.'})

def export_review():
    ex,u,n=dataset();manifest=json.loads((OUT/'frozen_shortlist.json').read_text());names=['E1','L1_C1']+[c['name'] for c in manifest['new_shortlist']]
    tables={name:pd.read_csv(OUT/'runs'/f'screen__{name}_s467'/'selection_predictions.csv').set_index('example_id') for name in names}
    hist=next(c['name'] for c in manifest['new_shortlist'] if c['family'].startswith('W'));cur='E1'
    old=set()
    for p in [Path('results/history_models/sampled_dev_disagreements.jsonl'),Path('results/midterm/sampled_dev_errors.jsonl')]:
        if p.exists():old.update(r['example_id'] for r in read_jsonl(p))
    rng=np.random.default_rng(947);chosen=[];tasks=set();bytraj={}
    for e in ex:bytraj.setdefault(e['trajectory_id'],[]).append(e)
    for category in ['current_correct_history_wrong','history_correct_current_wrong','all_miss','neutral_error']:
        for domain in sorted({e['domain'] for e in ex[n:]}):
            candidates=[]
            for e in ex[n:]:
                key=e['example_id'];y=e['label'];pc=int(tables[cur].loc[key,'prediction']);ph=int(tables[hist].loc[key,'prediction'])
                ok={'current_correct_history_wrong':pc==y and ph!=y,'history_correct_current_wrong':ph==y and pc!=y,'all_miss':all(int(t.loc[key,'prediction'])!=y for t in tables.values()),'neutral_error':y==0 and any(int(t.loc[key,'prediction'])!=y for t in tables.values())}[category]
                if ok and e['domain']==domain and key not in old and e['task_id'] not in tasks:candidates.append(e)
            if candidates:
                e=candidates[int(rng.integers(len(candidates)))];chosen.append((category,e));tasks.add(e['task_id'])
    records=[]
    provenance={m['example_id']:m for m in read_jsonl(ROOT/'candidate_provenance.jsonl')}
    for category,e in chosen:
        previous=[p for p in bytraj[e['trajectory_id']] if p['step_index']<e['step_index']]
        records.append({'example_id':e['example_id'],'task_id':e['task_id'],'group':e['leakage_group_id'],'domain':e['domain'],'category':category,'visible_instructions':e['task_text'],'history':[{'message_index':p['message_index'],'step_index':p['step_index'],'action':p['current_text'],'observation':p['observation_text']} for p in previous],'current_action':e['current_text'],'immediate_observations':e['observation_text'],'label':e['label'],'predictions':{name:{'label':int(t.loc[e['example_id'],'prediction']),'probabilities':t.loc[e['example_id'],['prob_-1','prob_0','prob_1']].astype(float).tolist()} for name,t in tables.items()},'selected_chunk_provenance':provenance[e['example_id']],'review_status':'awaiting assistant inspection; personal user review pending'})
    write_jsonl(OUT/'review_examples.jsonl',records)
    page=['<!doctype html><meta charset="utf-8"><title>Development evidence review</title><style>body{max-width:1100px;margin:auto;font:16px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}article{border-top:2px solid #456;padding:1em}</style><h1>Development disagreements</h1><p>Assistant-conducted inspection; not an independent human study. Selection emphasizes disagreements and is not prevalence-representative. User review pending.</p>']
    for r in records:
        page.append('<article><h2>'+html.escape(r['example_id'])+'</h2><p>'+html.escape(r['category'])+'</p><pre>'+html.escape(json.dumps(r['predictions'],indent=2))+'</pre>')
        for key in ['visible_instructions','history','current_action','immediate_observations']:
            value=r[key] if isinstance(r[key],str) else json.dumps(r[key],indent=2,ensure_ascii=False)
            page.append('<details'+(' open' if key=='current_action' else '')+'><summary>'+key+'</summary><pre>'+html.escape(value)+'</pre></details>')
        page.append('</article>')
    (OUT/'personal_review.html').write_text('\n'.join(page));print('Exported',len(records),'review examples')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['sensitivity','review']);p.add_argument('--device',default='cuda');a=p.parse_args()
    if a.command=='sensitivity':sensitivity(a.device)
    else:export_review()
