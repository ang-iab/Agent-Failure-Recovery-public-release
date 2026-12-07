"""Versioned feature cache. Embeddings are reused only for single-call blocks."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.data import trajectory_id
from agent_error.evidence.common import authorized_rows
from agent_error.representations import fingerprint
from agent_error.io import write_json,sha256
from .common import OUT,ART,OLD,ScopedData,event,once
from .extraction import RULES,SCHEMA_NAMES,META_NAMES,CONTROL_SCHEMA_NAMES,Extractor

def signature():
    return {'rules':RULES,'extractor_sha256':sha256(Path(__file__).with_name('extraction.py')),
            'safe_parser_sha256':sha256(Path('src/agent_error/episodes/relations.py')),
            'encoder':OLD['encoder'],'input_contract':'existing allowlisted instruction indices, action and immediate real tool indices; no top-level fields; post-action',
            'embedding_scope':'whole action/result component only when each paired block has exactly one call and all real results are associated; no new encoding',
            'schema_names':SCHEMA_NAMES,'revision_metadata_names':META_NAMES,'control_schema_names':CONTROL_SCHEMA_NAMES}

def build():
    data=ScopedData();data.validate();sig=signature();key=fingerprint(sig);root=ART/'features'/key
    if (OUT/'feature_manifest.json').exists():
        old=json.loads((OUT/'feature_manifest.json').read_text());assert old['signature']==sig,'Version source before replacing frozen features'
        print('Existing features retained');return
    # F/S only, named by plan. Membership is checked before record decoding.
    approved={}
    for plan in ['screen','outer1','outer2','outer3']:
        for part in ['fit','selection']:
            ids,ex=data.load(plan,part);approved.update(zip(ids,ex))
    assert set(approved)==set(data.meta.index),'Some inputs require later C/E authorization'
    # Drop supervised targets before invoking raw parsing or association logic.
    safe={i:{k:v for k,v in e.items() if k!='label'} for i,e in approved.items()}
    bytraj={}
    for i,e in safe.items():bytraj.setdefault(e['trajectory_id'],[]).append((i,e))
    n=len(data.meta);sf=np.zeros((n,8),np.float32);cf=sf.copy();rm=np.zeros((n,12),np.float32);previous=np.full(n,-1,np.int64)
    available=np.zeros((n,2),bool);summary=[];root.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    with (root/'provenance.jsonl').open('w') as f:
        for raw in authorized_rows(list(safe.values())):
            extractor=Extractor();tid=trajectory_id(raw);blocks=sorted(bytraj[tid],key=lambda x:x[1]['step_index']);byordinal={e['step_index']:i for i,e in blocks}
            for i,e in blocks:
                r=extractor.step(raw['messages'],e['message_index'],e['tool_message_indices'],e['instruction_message_indices'],e['step_index'])
                sf[i]=np.log1p(r['schema_features']);cf[i]=np.log1p(r['control_schema_features'])
                meta=np.array(r['revision_metadata'],np.float32);rm[i]=np.sign(meta)*np.log1p(np.abs(meta))
                available[i]=[r['schema_available'],r['revision_available']]
                if r['pair']:
                    p=r['pair']['previous'];previous[i]=byordinal[p['ordinal']]
                    assert safe[int(previous[i])]['trajectory_id']==tid
                    assert p['action_message']<e['message_index']
                row={'index':i,'example_id':e['example_id'],'trajectory_id':tid,'domain':e['domain'],
                     'component':e['leakage_group_id'],'split':e['split'],**r}
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
                summary.append({k:row[k] for k in ['index','example_id','trajectory_id','domain','component','split','schema_available','schema_violation','revision_available','pair_unavailable_reason','capped']} |
                               {'pair_rule':r['pair']['association_rule'] if r['pair'] else None,
                                'prior_structured_error':bool(r['pair'] and r['pair']['previous']['status']=='error')})
    order=data.meta.example_id.tolist();np.savez_compressed(root/'features.npz',schema=sf,control_schema=cf,revision_meta=rm,previous=previous,availability=available,ids=np.array(order))
    frame=pd.DataFrame(summary).sort_values('index');assert frame['index'].tolist()==list(range(n))
    frame.to_csv(root/'availability.csv',index=False)
    coverage=[]
    screen=data.plans['screen']
    for part in ['fit','selection']:
        subset=frame[frame['index'].isin(screen[part])]
        for domain,df in [('all',subset),*subset.groupby('domain')]:
            row={'partition':'screen_'+part,'domain':domain,'steps':len(df),'components':df.component.nunique()}
            for k in ['schema_available','schema_violation','revision_available','prior_structured_error','capped']:
                row[k+'_steps']=int(df[k].sum());row[k+'_components']=df.loc[df[k],'component'].nunique()
            row['both_unavailable_steps']=int((~df.schema_available & ~df.revision_available).sum());coverage.append(row)
    pd.DataFrame(coverage).to_csv(OUT/'applicability_audit.csv',index=False)
    result={'signature':sig,'cache_key':key,'root':str(root),'files':{p.name:sha256(p) for p in root.iterdir()},
            'steps':n,'seconds':time.perf_counter()-started,'new_encoder_calls':0,
            'audit_counts_scope':'original screen fitting/development groups only; no outer evaluation scores or test rows',
            'labels_used_to_construct_features':False,'group_split_preserved':True}
    once(OUT/'feature_manifest.json',result);event('features','complete',cache_key=key,seconds=result['seconds'])
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)

if __name__=='__main__':build()
