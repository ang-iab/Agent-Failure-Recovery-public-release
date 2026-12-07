"""Training/development provenance audit; raw original-test text is never deserialized."""
import argparse, json, re, zlib, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from agent_error.data import render_message, extract_examples, trajectory_id
from agent_error.io import write_json,sha256
from agent_error.representations import ComponentCache,token_chunks
from .common import OUT,ENC,dataset,authorized_rows,environment
from .partitions import build

RULE={'version':'visible_solution_v1','unit':'retrieved numbered search-result snippet, split at numbered headings or =======','source_pattern':r'gaia[_ /-](?:validation|benchmark)|metadata\.jsonl|agents-course|Annotation steps|Final answer','solution_pattern':r'Answer\s*:|Annotation steps|Final answer|Searched.{0,80}\\n[0-9]','scope':'tool response content only; both patterns required within same snippet; no top-level reference fields','limitations':'Conservative explicit solution/annotation marker screen; misses implicit and unmarked solutions; not proof of complete contamination detection.'}

def suspicious_snippets(text):
    try: content=json.loads(text).get('content',text)
    except (ValueError,AttributeError): content=text
    parts=re.split(r'(?=\n\d+\. \[)|=======',content)
    return [p for p in parts if re.search(RULE['source_pattern'],p,re.I|re.S) and re.search(RULE['solution_pattern'],p,re.I|re.S)]

def run(device):
    examples,u,n=dataset();plans=build(examples,n)
    tok=AutoTokenizer.from_pretrained(ENC['path'],local_files_only=True)
    target=next(e for e in examples if e['example_id']=='gaia_dev:19:4:4')
    rows={trajectory_id(r):r for r in authorized_rows(examples)}
    raw=rows[target['trajectory_id']];reconstructed='\n'.join(render_message(raw['messages'][i]) for i in target['tool_message_indices'])
    assert reconstructed==target['observation_text']
    text=reconstructed;ids=tok.encode(text,add_special_tokens=False,truncation=False)
    chunks=[ids[i:i+382] for i in range(0,len(ids),382)]
    hashes=[hashlib.sha256(np.array(c,dtype=np.int32).tobytes()).hexdigest() for c in chunks]
    lines=text.splitlines();counts=Counter(lines)
    nonempty=[line for line in lines if line.strip()]
    try: obj=json.loads(raw['messages'][target['tool_message_indices'][0]]['content'])
    except ValueError: obj={}
    records=[]
    for row in rows.values():
        for ex in extract_examples(row):
            if ex['example_id']==target['example_id']: assert ex['observation_text']==text
            for mi in ex['tool_message_indices']:
                snippets=suspicious_snippets(row['messages'][mi]['content'])
                for s in snippets:
                    records.append({'trajectory_id':ex['trajectory_id'],'example_id':ex['example_id'],'split':next(e['split'] for e in examples if e['trajectory_id']==ex['trajectory_id']),'message_index':mi,'visible_after_assistant_message_index':ex['message_index'],'passage':s})
    write_json(OUT/'screening_rule.json',RULE)
    write_json(OUT/'visible_solution_passages.json',records)
    known=rows['gaia_dev:49:0'];passage=known['messages'][3]['content']
    knownparts=suspicious_snippets(passage)
    write_json(OUT/'benchmark_answer_provenance.json',{'trajectory_id':'gaia_dev:49:0','split':'dev','message_index':3,'visible_after_assistant':2,'available_as_history_at':4,'classification':'agent-visible published benchmark solution/annotation material; not hidden-label leakage','evidence':knownparts,'ordinary_evidence_retained':'PubMed, Wikipedia and molecular biology snippets without explicit benchmark/solution markers are not screened.','rule_sha256':sha256(OUT/'screening_rule.json')})
    body=obj.get('content','') if isinstance(obj,dict) else ''; decoded=body.splitlines()
    extreme={'decoded_body_characters':len(body),'decoded_body_lines':len(decoded),'decoded_duplicate_line_fraction':1-len(set(decoded))/max(1,len(decoded)),'decoded_duplicate_line_character_fraction':1-sum(map(len,set(decoded)))/max(1,sum(map(len,decoded))),'current_action':target['current_text'],'visible_user_request':target['task_text'][-2500:],'example_id':target['example_id'],'split':'train','source_path':'data/raw/gaia_dev/test.jsonl','query_index':19,'sample_index':4,'assistant_message_index':target['message_index'],'tool_message_indices':target['tool_message_indices'],'extraction':'join(render_message(messages[i]) for immediate tool_message_indices); exact equality asserted against processed observation_text','characters':len(text),'tokens':len(ids),'chunks':len(chunks),'tokenizer_revision':ENC['revision'],'max_length':384,'content_capacity':382,'duplicate_chunk_fraction':1-len(set(hashes))/len(hashes),'duplicate_nonempty_line_character_fraction':1-sum(len(x) for x in set(nonempty))/sum(map(len,nonempty)),'zlib_compression_fraction':len(zlib.compress(text.encode()))/len(text.encode()),'raw_content_keys':list(obj) if isinstance(obj,dict) else [],'prefix':text[:1000],'suffix':text[-1000:],'raw_content_characters':[len(raw['messages'][i]['content']) for i in target['tool_message_indices']],'source_matches_processed':True,'interpretation':'The read_file call returns the words_alpha dictionary from github.com/dwyl/english-words, explicitly requested for a Boggle task. The raw response already contains 370105 distinct word lines. Exact equality rules out duplication introduced by this extraction; upstream source authenticity is not independently verified. Chunk mean retains all token contributions but discards within/across-chunk relations.'}
    cache=ComponentCache(Path('.cache/component_embeddings'),ENC)
    old=cache.get(text);assert old[1]==len(ids) and old[2]==len(chunks)
    # Small direct reference: one short and one multichunk authorized component, original FP32 pooling.
    import torch
    from transformers import AutoModel
    model=AutoModel.from_pretrained(ENC['path'],local_files_only=True).to(device).eval().requires_grad_(False)
    references=[]
    chosen=[examples[0]['current_text'],next(e['observation_text'] for e in examples if 3500<len(e['observation_text'])<4500)]
    for s in chosen:
        ch,w=token_chunks(tok,s,384);batch=tok.pad(ch,padding=True,return_tensors='pt').to(device)
        with torch.inference_mode():
            h=model(**batch).last_hidden_state;mask=batch['attention_mask'].unsqueeze(-1)
            v=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1).cpu().numpy()
        v=np.average(v,axis=0,weights=w);v=v/np.linalg.norm(v);saved=cache.get(s)[0]
        references.append({'content_sha256':hashlib.sha256(s.encode()).hexdigest(),'chunks':len(ch),'max_abs_difference':float(np.max(abs(saved-v))),'cosine':float(saved@v)})
        assert np.allclose(saved,v,atol=3e-6)
    cache.close();extreme['cache_reference_checks']=references
    write_json(OUT/'extreme_observation_audit.json',extreme);write_json(OUT/'environment.json',environment())
    print(json.dumps(extreme,indent=2));print('screened source snippets',len(records),'trajectories',len({r['trajectory_id'] for r in records}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');args=p.parse_args();run(args.device)
