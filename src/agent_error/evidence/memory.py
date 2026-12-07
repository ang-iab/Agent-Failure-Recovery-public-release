"""Prefix-correct per-message chunks and fixed local evidence retrieval.

No trainable retrieval, global document store, labels, or future inputs. Candidate
vectors retain source message and token intervals; history never contains q_t.
"""
from __future__ import annotations
import argparse,json,hashlib,time,sqlite3,re
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer,AutoModel
import torch
from agent_error.data import render_message,trajectory_id
from agent_error.io import write_json,write_jsonl,sha256
from agent_error.representations import fingerprint
from .common import OUT,ART,ENC,dataset,authorized_rows

MEMORY_CONFIG={'version':1,'encoder_revision':ENC['revision'],'max_length':384,'pooling':'masked token mean including specials then L2','chunk_content':382,'scope':'allowlisted individual visible messages','dtype':'float32'}
ROOT=ART/'memory'/fingerprint(MEMORY_CONFIG)

def words(text): return set(re.findall(r'[a-z0-9]{3,}',text.lower()))

def chunk_hash(ids,config=MEMORY_CONFIG):
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()+np.asarray(ids,dtype=np.int32).tobytes()).hexdigest()

def tokenize_message(tok,text):
    if not text.strip(): return []
    ids=tok.encode(text,add_special_tokens=False,truncation=False)
    return [(start,ids[start:start+382]) for start in range(0,len(ids),382)]

def select_candidates(records,query_words,query_vector,vectors,chunk_words,ncur=24,nhist=7):
    """6 policy/4 action/14 observation quotas, redistribute free slots; history separate."""
    def score(r):
        w=chunk_words[r['chunk_id']]
        lexical=len(query_words&w)/max(1,len(query_words))
        dense=float(query_vector@vectors[r['chunk_id']])
        return dense+.7*lexical+.015/(1+r['age'])
    current=[r for r in records if r['age']==0];hist=[r for r in records if r['age']>0]
    picked=[]
    quotas={0:max(1,ncur//4),1:max(1,ncur//6),2:ncur-max(1,ncur//4)-max(1,ncur//6)}
    for role in [1,2,0]:
        pool=[r for r in current if r['role']==role]
        # Complete action summary remains separately available. Preserve first/last action chunks.
        reserved=([pool[0],pool[-1]] if len(pool)>1 else pool) if role==1 else []
        for r in reserved+sorted(pool,key=score,reverse=True):
            if r not in picked and sum(s['role']==role for s in picked)<quotas[role]: picked.append(r)
    for r in sorted(current,key=score,reverse=True):
        if len(picked)>=ncur:break
        if r not in picked:picked.append(r)
    history=[]
    # Protect action and result from each of two most recent available steps.
    for age in sorted({r['age'] for r in hist})[:2]:
        for role in [1,2]:
            pool=[r for r in hist if r['age']==age and r['role']==role]
            if pool and len(history)<nhist:history.append(max(pool,key=score))
    for r in sorted(hist,key=score,reverse=True):
        if len(history)>=nhist:break
        if r not in history:history.append(r)
    return picked,history

def build(device='cuda'):
    examples,u,_=dataset();ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'complete.json').exists(): print('Existing complete memory cache',ROOT);return
    assert json.loads((Path(ENC['path'])/'download_manifest.json').read_text())['revision']==ENC['revision']
    assert json.loads((Path(ENC['path'])/'sentence_bert_config.json').read_text())['max_seq_length']==384
    tok=AutoTokenizer.from_pretrained(ENC['path'],local_files_only=True)
    assert tok.num_special_tokens_to_add(pair=False)==2
    construction_started=time.perf_counter();chunks=[];hash_to_id={};text_chunks={};message_map={};rows={}
    for row in authorized_rows(examples):
        tid=trajectory_id(row);rows[tid]=row
    allowed={}
    for ex in examples:
        allowed.setdefault(ex['trajectory_id'],set()).update(ex['source_message_indices'])
    for tid in sorted(allowed):
        for mi in sorted(allowed[tid]):
            message=rows[tid]['messages'][mi];text=render_message(message)
            key=hashlib.sha256(text.encode()).hexdigest()
            if key not in text_chunks:
                refs=[]
                for offset,ids in tokenize_message(tok,text):
                    h=chunk_hash(ids)
                    if h not in hash_to_id:hash_to_id[h]=len(chunks);chunks.append(ids)
                    refs.append({'chunk_id':hash_to_id[h],'token_start':offset,'token_end':offset+len(ids)})
                text_chunks[key]=refs
            message_map[f'{tid}@{mi}']={'message_index':mi,'role':message['role'],'content_sha256':key,'chunks':text_chunks[key]}
    write_json(ROOT/'message_chunks.json',message_map)
    offsets=np.cumsum([0]+[len(c) for c in chunks]);flat=np.concatenate(chunks).astype(np.int32)
    np.savez_compressed(ROOT/'tokens.npz',ids=flat,offsets=offsets)
    db=sqlite3.connect(ROOT/'chunk_cache.sqlite3');db.execute('CREATE TABLE IF NOT EXISTS chunks(hash TEXT PRIMARY KEY,vector BLOB)')
    vectors=np.zeros((len(chunks),768),np.float32);pending=[];missing=[]
    for h,i in hash_to_id.items():
        r=db.execute('SELECT vector FROM chunks WHERE hash=?',(h,)).fetchone()
        if r:vectors[i]=np.frombuffer(r[0],np.float32)
        else: missing.append((h,i))
    model=AutoModel.from_pretrained(ENC['path'],local_files_only=True).to(device).eval().requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    encode_start=time.perf_counter()
    for b in range(0,len(missing),32):
        batchids=missing[b:b+32]
        inp=[tok.prepare_for_model(chunks[i],add_special_tokens=True,return_attention_mask=True) for _,i in batchids]
        batch=tok.pad(inp,padding=True,return_tensors='pt').to(device)
        with torch.inference_mode():
            h=model(**batch).last_hidden_state;mask=batch['attention_mask'].unsqueeze(-1)
            vv=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1).cpu().numpy()
        for (key,i),v in zip(batchids,vv):vectors[i]=v;db.execute('INSERT OR REPLACE INTO chunks VALUES (?,?)',(key,v.tobytes()))
        if b%1024==0:db.commit();print('encoded',b,'/',len(missing),flush=True)
    db.commit();db.close();torch.cuda.synchronize() if device.startswith('cuda') else None
    encode_seconds=time.perf_counter()-encode_start;del model
    np.save(ROOT/'vectors.npy',vectors)
    chunk_words=[words(tok.decode(ids)) for ids in chunks]
    bytraj={}
    for ex in examples:bytraj.setdefault(ex['trajectory_id'],[]).append(ex)
    metadata=[];candidates=np.full((len(examples),31),-1,np.int32);roles=np.zeros((len(examples),31),np.int64);ages=np.zeros((len(examples),31),np.float32);changes=np.zeros_like(ages)
    positions={e['example_id']:i for i,e in enumerate(examples)}
    for tid,steps in bytraj.items():
        steps.sort(key=lambda e:e['step_index']);past=[]
        for ex in steps:
            i=positions[ex['example_id']];records=[]
            user_indices=[mi for mi in ex['instruction_message_indices'] if rows[tid]['messages'][mi]['role']=='user']
            for role,indices in [(0,ex['instruction_message_indices']),(1,[ex['message_index']]),(2,ex['tool_message_indices'])]:
                for mi in indices:
                    for ref in message_map[f'{tid}@{mi}']['chunks']:
                        records.append({**ref,'role':role,'source_message_index':mi,'age':0,'user_change':0,'source_step_index':ex['step_index']})
            for prior in past:
                for r in prior:
                    records.append(dict(r,age=ex['step_index']-r['source_step_index'],user_change=int(any(r['source_message_index']<mi<ex['message_index'] for mi in user_indices))))
            latest=rows[tid]['messages'][user_indices[-1]]['content'] if user_indices else ''
            query=words(latest+' '+ex['current_text']);qvec=u[i,:768]+u[i,768:1536];qvec=qvec/max(1e-12,np.linalg.norm(qvec))
            current,history=select_candidates(records,query,qvec,vectors,chunk_words)
            for start,selected in [(0,current),(24,history)]:
                for j,r in enumerate(selected,start):
                    candidates[i,j]=r['chunk_id'];roles[i,j]=r['role'];ages[i,j]=r['age'];changes[i,j]=r['user_change']
            assert all(r['source_message_index']<ex['message_index'] and r['role'] in [1,2] for r in history)
            assert all(r['source_message_index']<=ex['prediction_end_index'] for r in current+history)
            curall=[r for r in records if r['age']==0]
            metadata.append({'example_id':ex['example_id'],'current':current,'history':history,'available_current_chunks':len(curall),'available_observation_chunks':sum(r['role']==2 for r in curall),'selected_observation_chunks':sum(r['role']==2 for r in current),'available_history_chunks':len(records)-len(curall),'latest_user_message_index':user_indices[-1] if user_indices else None,'visible_user_count':len(user_indices)})
            past.append([r for r in curall if r['role'] in [1,2]])
    np.savez_compressed(ROOT/'candidates.npz',ids=candidates,roles=roles,ages=ages,changes=changes,example_ids=np.array([e['example_id'] for e in examples]))
    byid={m['example_id']:m for m in metadata};metadata=[byid[e['example_id']] for e in examples]
    write_jsonl(ROOT/'candidate_provenance.jsonl',metadata)
    stats={'configuration':MEMORY_CONFIG,'n_examples':len(examples),'unique_message_texts':len(text_chunks),'unique_chunks':len(chunks),'newly_encoded_chunks':len(missing),'encoder_seconds':encode_seconds,'construction_seconds':time.perf_counter()-construction_started,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,'original_test_used':False,'current_slots':24,'history_slots':7,'null_slot':1,'observation_omitted_examples':sum(m['available_observation_chunks']>m['selected_observation_chunks'] for m in metadata),'current_chunk_omitted_examples':sum(m['available_current_chunks']>len(m['current']) for m in metadata),'history_chunk_omitted_examples':sum(m['available_history_chunks']>len(m['history']) for m in metadata),'max_source_chunks':max(m['available_current_chunks'] for m in metadata),'all_source_chunks_retained_in_registry':True,'presence':'candidate id -1 masked; zero embedding; role presence recorded in model input','retrieval':'within visible trajectory only; frozen cosine + .7 query word-overlap + .015/(1+age), no fitted retrieval'}
    write_json(ROOT/'complete.json',stats);write_json(OUT/'memory_manifest.json',{**stats,'artifact':str(ROOT),'artifact_hashes':{p.name:sha256(p) for p in ROOT.glob('*') if p.is_file()}})
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');a=p.parse_args();build(a.device)
