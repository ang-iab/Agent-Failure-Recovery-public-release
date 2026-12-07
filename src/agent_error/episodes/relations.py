"""Bounded, provenance-preserving relations from allowlisted visible messages.

Only JSON or a whitelisted literal syntax is parsed. No evaluation, imports,
calls, schema invention, global retrieval, or annotation-dependent inputs occur.
Tool returns are reported observations, not proof of real-world truth.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import re
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.data import trajectory_id
from agent_error.io import write_json,write_jsonl,sha256
from agent_error.evidence.common import authorized_rows
from .common import OUT,ART,dataset,event

RULES={'version':'bound_relations_v1','max_parse_chars':262144,'max_scan_chars':1000000,
       'max_documents':128,'max_records_per_message':512,'max_scalar_chars':256,
       'max_depth':12,'max_active_facts':4096,'max_operations':128,'max_support_events':64,
       'literal_nodes':20000,'identifier_keys':'id, *_id, *_number, uuid, sku',
       'comparison':'exact entity+field, compatible scalar type; no conflict from absence',
       'no_future_or_true_labels':True}
NAMES=['relation_applicable','schema_applicable','schema_missing','schema_type_conflict','schema_enum_conflict','schema_unknown',
       'argument_result_id_match','argument_result_id_conflict','request_argument_id_match','request_argument_id_conflict',
       'argument_result_value_match','argument_result_value_conflict','argument_result_unknown',
       'claim_match','claim_conflict','claim_unknown','changed_observation','simultaneous_conflict',
       'older_evidence_references','evidence_age_mean','evidence_age_max','operation_success','operation_error',
       'completion_status_match','completion_status_conflict','completion_status_unknown',
       'bound_entities','field_records','unresolved_messages','truncated','parsed_calls','user_change']
CONTROL_NAMES=['step_index','instruction_chars','action_chars','observation_chars','prior_observation_chars',
    'visible_user_count','current_tool_messages','prior_tool_messages','native_calls','parsed_calls','argument_keys',
    'instruction_words_bounded','action_words_bounded','observation_words_bounded','action_numbers_bounded',
    'observation_numbers_bounded','instruction_numbers_bounded','current_error_flags','current_success_flags',
    'prior_error_flags','prior_success_flags','parsed_scalar_count','string_values','numeric_values','boolean_values',
    'null_values','unbound_record_count','unresolved_messages','truncated','empty_observation','user_change','completion_words']
ROOT=ART/'relations'

def _literal(node,depth=0):
    """Decode an explicit whitelist of AST data nodes; never evaluate an AST."""
    if depth>32:raise ValueError('literal depth')
    if isinstance(node,ast.Constant) and type(node.value) in [str,int,float,bool,type(None)]:return node.value
    if isinstance(node,(ast.List,ast.Tuple)):return [_literal(n,depth+1) for n in node.elts]
    if isinstance(node,ast.Dict):
        keys=[_literal(k,depth+1) for k in node.keys]
        if not all(isinstance(k,str) for k in keys):raise ValueError('non-string data key')
        return dict(zip(keys,[_literal(v,depth+1) for v in node.values]))
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
        v=_literal(node.operand,depth+1)
        if type(v) not in [int,float]:raise ValueError('non-numeric unary value')
        return -v if isinstance(node.op,ast.USub) else v
    raise ValueError('not literal data')

def parse_data(text: str):
    if len(text)>RULES['max_parse_chars']:raise ValueError('bounded parser')
    try:return json.loads(text)
    except (ValueError,RecursionError):
        node=ast.parse(text,mode='eval')
        if sum(1 for _ in ast.walk(node))>RULES['literal_nodes']:raise ValueError('literal node cap')
        return _literal(node.body)

@lru_cache(maxsize=2048)
def documents(text: str):
    """Stream balanced visible structures; report capped/unresolved content.

    Large arrays yield bounded direct record objects, without materializing the
    entire array. Long quoted free text (e.g., the dictionary) is not guessed into
    records. Spans refer to the original message content.
    """
    docs=[];truncated=len(text)>RULES['max_scan_chars'];stack=[];quote=None;escape=False
    for pos,char in enumerate(text[:RULES['max_scan_chars']]):
        if quote:
            if escape:escape=False
            elif char=='\\':escape=True
            elif char==quote:quote=None
            continue
        # Only quote handling inside a structure: prose apostrophes are not delimiters.
        if stack and char in ['"',"'"]:quote=char;continue
        if char in '[{':stack.append((char,pos))
        elif char in ']}' and stack:
            opening,start=stack.pop()
            if (opening,char) not in [('[',']'),('{','}')]:stack=[];continue
            whole=not stack
            large_array_record=len(text)>RULES['max_parse_chars'] and opening=='{' and stack and stack[-1][0]=='['
            if not (whole or large_array_record):continue
            if pos+1-start>RULES['max_parse_chars']:truncated=True;continue
            try:value=parse_data(text[start:pos+1])
            except (ValueError,SyntaxError,RecursionError,TypeError):continue
            if isinstance(value,(dict,list)):docs.append((value,start,pos+1))
            if len(docs)>=RULES['max_documents']:truncated=True;break
    return docs,bool(truncated or stack),not bool(docs)

def identifier(key: str) -> bool:
    key=key.lower()
    return key in {'id','uuid','sku'} or key.endswith('_id') or key.endswith('_number')

def scalar_type(value) -> str:
    return {str:'string',bool:'boolean',int:'number',float:'number',type(None):'missing'}.get(type(value),'unsupported')

def entity_key(field,value):
    return json.dumps([field,scalar_type(value),value],ensure_ascii=False,separators=(',',':'))

def explicit_status(obj) -> str:
    if not isinstance(obj,dict):return 'unknown'
    if obj.get('error') not in [None,False,'',0,[],{}] or obj.get('success') is False:return 'error'
    if obj.get('success') is True:return 'success'
    status=obj.get('status')
    if isinstance(status,str):
        if status.lower() in {'error','failed','failure'}:return 'error'
        if status.lower() in {'ok','success','succeeded','complete','completed'}:return 'success'
    return 'unknown'

def records(value,source_message,visible_at_step,source_path='$',span=None,anchors=None,role='observation'):
    result=[];state={'truncated':False,'unresolved':0};anchors=anchors or {}
    def walk(obj,path,entity=None,field_path='',depth=0,status='unknown'):
        if len(result)>=RULES['max_records_per_message'] or depth>RULES['max_depth']:
            state['truncated']=True;return
        if isinstance(obj,dict):
            ids={k:v for k,v in obj.items() if identifier(k) and type(v) in [str,int] and len(str(v))<=256}
            matched=[(k,v) for k,v in ids.items() if k in anchors and type(anchors[k])==type(v) and anchors[k]==v]
            owner=matched if len(matched)==1 else [('id',ids['id'])] if 'id' in ids else list(ids.items())
            if len(owner)==1:entity=entity_key(*owner[0]);field_path=''
            elif len(ids)>1:entity=None;field_path=''
            own_status=explicit_status(obj);status=own_status if own_status!='unknown' else status
            for key,v in obj.items():
                if not isinstance(key,str):state['unresolved']+=1;continue
                child=f'{field_path}.{key}' if field_path else key
                # Unit is supported only by an explicit value/unit pair, never guessed for all numbers.
                if key=='value' and scalar_type(v)!='unsupported' and isinstance(obj.get('unit'),str):
                    add(v,path+'.value',entity,child,status,obj['unit']);continue
                walk(v,path+'.'+key,entity,child,depth+1,status)
        elif isinstance(obj,list):
            for j,v in enumerate(obj):
                if len(result)>=RULES['max_records_per_message']:state['truncated']=True;break
                walk(v,f'{path}[{j}]',entity,f'{field_path}[{j}]',depth+1,status)
        else:add(obj,path,entity,field_path,status,None)
    def add(v,path,entity,field,status,unit):
        typ=scalar_type(v)
        if typ=='unsupported' or isinstance(v,str) and len(v)>RULES['max_scalar_chars']:
            state['unresolved']+=1;return
        if len(result)>=RULES['max_records_per_message']:state['truncated']=True;return
        result.append({'entity':entity,'field':field,'value':v,'unit_or_type':unit or typ,'scalar_type':typ,
                       'operation_status':status,'source_message':source_message,'source_path':path,
                       'source_span':span,'visible_at_step':visible_at_step,'role':role})
    walk(value,source_path)
    return result,state

def compatible(a,b):
    if a['scalar_type']=='missing' or b['scalar_type']=='missing':return None
    if a['scalar_type']!=b['scalar_type'] or a['unit_or_type']!=b['unit_or_type']:return None
    return a['value']==b['value']

def calls(message):
    result=[]
    for j,call in enumerate(message.get('tool_calls',[])):
        f=call.get('function',{});args=f.get('arguments')
        if isinstance(args,str):
            try:args=parse_data(args)
            except (ValueError,SyntaxError,RecursionError,TypeError):args=None
        if isinstance(f.get('name'),str):result.append({'name':f['name'],'arguments':args,'source_path':f'$.tool_calls[{j}].function.arguments','call_id':call.get('id')})
    if result:return result
    text=message.get('content','')
    fragments=[m.group(1) for m in re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>',text,re.S)]
    if text.lstrip().startswith(('[','{')):fragments.append(text.strip())
    for fragment in fragments:
        if len(fragment)>RULES['max_parse_chars']:continue
        try:
            obj=parse_data(fragment)
            for f in obj if isinstance(obj,list) else [obj]:
                if isinstance(f,dict) and isinstance(f.get('name'),str) and 'arguments' in f:
                    result.append({'name':f['name'],'arguments':f['arguments'],'source_path':'$.content::<literal call>','call_id':None})
        except (ValueError,SyntaxError,TypeError,RecursionError):
            # Parse call syntax without invoking it; only literal keyword values are supported.
            try:
                node=ast.parse(fragment,mode='eval').body
                nodes=node.elts if isinstance(node,ast.List) else [node]
                for call in nodes:
                    if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.args:continue
                    if any(k.arg is None for k in call.keywords):continue
                    args={k.arg:_literal(k.value) for k in call.keywords}
                    result.append({'name':call.func.id,'arguments':args,'source_path':'$.content::<literal call>','call_id':None})
            except (ValueError,SyntaxError,TypeError,RecursionError):pass
    return result

def schemas_from(obj):
    if isinstance(obj,dict):
        if isinstance(obj.get('name'),str) and isinstance(obj.get('parameters'),dict) and isinstance(obj['parameters'].get('properties'),dict):yield obj['name'],obj['parameters']
        for v in obj.values():
            if isinstance(v,(dict,list)):yield from schemas_from(v)
    elif isinstance(obj,list):
        for v in obj:yield from schemas_from(v)

def conforms(value,typ):
    check={'string':lambda:type(value) is str,'integer':lambda:type(value) is int,'number':lambda:type(value) in [int,float],
           'float':lambda:type(value) in [int,float],'boolean':lambda:type(value) is bool,'object':lambda:type(value) is dict,
           'dict':lambda:type(value) is dict,'array':lambda:type(value) is list,'list':lambda:type(value) is list}
    return check[typ]() if typ in check else None

class Extractor:
    def __init__(self):
        self.schemas={};self.facts=OrderedDict();self.operations=[];self.instructions=set();self.latest_user='';self.latest_request=[]
        self.prior_obs_chars=0;self.prior_tools=0;self.prior_errors=0;self.prior_success=0

    def step(self,messages,action_index,tool_indices,instruction_indices,ordinal):
        f=dict.fromkeys(NAMES,0.);support=[];all_records=[];ages=[];new_users=0;unresolved=0;truncated=False
        def note(kind,left=None,right=None,**details):
            if len(support)<RULES['max_support_events']:support.append({'kind':kind,'left':left,'right':right,**details})
        for mi in instruction_indices:
            assert mi<action_index
            if mi in self.instructions:continue
            self.instructions.add(mi);m=messages[mi]
            docs,cap,unknown=documents(m['content']);truncated |= cap
            if m['role']=='system':
                for obj,a,b in docs:
                    for name,schema in schemas_from(obj):self.schemas[name]=(schema,mi,[a,b])
            elif m['role']=='user':
                new_users+=1;self.latest_user=m['content'];self.latest_request=[]
                for obj,a,b in docs:
                    rr,st=records(obj,mi,ordinal,span=[a,b],role='request');self.latest_request.extend(rr)
        action=messages[action_index];cc=calls(action);f['parsed_calls']=len(cc);f['user_change']=int(new_users>0)
        arguments=[];current_records=[];current_status=[];argument_keys=0
        for ci,call in enumerate(cc):
            args=call['arguments'];schema=self.schemas.get(call['name'])
            if isinstance(args,dict):
                argument_keys+=len(args);rr,st=records(args,action_index,ordinal,source_path=call['source_path'],role='request_action');arguments.extend(rr);all_records.extend(rr)
                truncated |= st['truncated'];unresolved+=st['unresolved']
            if not schema or not isinstance(args,dict):f['schema_unknown']+=1
            else:
                sch,mi,span=schema;f['schema_applicable']+=1
                for key in sch.get('required',[]):
                    if isinstance(key,str) and key not in args:f['schema_missing']+=1;note('explicit_required_argument_missing',schema_message=mi,schema_span=span,argument=key,action_message=action_index)
                for key,v in args.items():
                    rule=sch['properties'].get(key)
                    if not isinstance(rule,dict):continue
                    valid=conforms(v,rule.get('type'))
                    if valid is False:f['schema_type_conflict']+=1;note('explicit_schema_type_conflict',schema_message=mi,argument=key,expected=rule.get('type'),observed=scalar_type(v))
                    if isinstance(rule.get('enum'),list) and v not in rule['enum']:f['schema_enum_conflict']+=1;note('explicit_schema_enum_conflict',schema_message=mi,argument=key,value=v,enum=rule['enum'])
                # A non-conflicting explicit schema check is supporting evidence too.
                note('visible_schema_applied',schema_message=mi,schema_span=span,tool=call['name'])
            if isinstance(args,dict):
                request_ids={r['field']:r for r in self.latest_request if identifier(r['field'])}
                for key,v in args.items():
                    if not identifier(key) or key not in request_ids:continue
                    req=request_ids[key]
                    if scalar_type(v)!=req['scalar_type']:continue
                    match=v==req['value'];f['request_argument_id_match' if match else 'request_argument_id_conflict']+=1
                    note('request_argument_identifier',req,{'source_message':action_index,'source_path':call['source_path']+'.'+key,'value':v},match=match)
        for mi in tool_indices:
            assert action_index<mi
            m=messages[mi];matching=[c for c in cc if c['call_id'] and c['call_id']==m.get('tool_call_id')]
            call=matching[0] if len(matching)==1 else cc[0] if len(cc)==1 else None
            args=call['arguments'] if call and isinstance(call['arguments'],dict) else {}
            anchors={k:v for k,v in args.items() if identifier(k) and type(v) in [str,int]}
            docs,cap,unknown=documents(m['content']);truncated |= cap;unresolved+=int(unknown)
            statuses=[]
            for obj,a,b in docs:
                status=explicit_status(obj);statuses.append(status)
                rr,st=records(obj,mi,ordinal,span=[a,b],anchors=anchors);current_records.extend(rr);all_records.extend(rr)
                truncated |= st['truncated'];unresolved+=st['unresolved']
                if isinstance(obj,dict):
                    for key,v in anchors.items():
                        if key in obj and scalar_type(obj[key])==scalar_type(v):
                            match=obj[key]==v;f['argument_result_id_match' if match else 'argument_result_id_conflict']+=1
                            note('argument_result_identifier',{'source_message':action_index,'field':key,'value':v},{'source_message':mi,'source_path':'$.'+key,'value':obj[key]},match=match)
            status='error' if 'error' in statuses or re.match(r'^\s*(?:Error|Failed|Failure)\s*:',m['content'],re.I) else 'success' if 'success' in statuses else 'unknown'
            current_status.append(status)
            if status in ['success','error']:f['operation_'+status]+=1
            if call:self.operations.append({'name':call['name'],'anchors':anchors,'status':status,'source_message':mi,'visible_at_step':ordinal})
        # Only compare a value under an established identical entity and field.
        result_index={}
        for r in current_records:
            if r['entity'] and '[' not in r['field']:result_index.setdefault((r['entity'],r['field']),[]).append(r)
        for a in arguments:
            if not a['entity'] or identifier(a['field']) or '[' in a['field']:continue
            candidates=result_index.get((a['entity'],a['field']),[])
            if len(candidates)!=1 or candidates[0]['operation_status']=='error':f['argument_result_unknown']+=1;continue
            b=candidates[0];match=compatible(a,b)
            if match is None:f['argument_result_unknown']+=1;continue
            f['argument_result_value_match' if match else 'argument_result_value_conflict']+=1;note('bound_argument_result_value',a,b,match=match)
        # Claims are not inserted into facts. Structured claims can be checked;
        # natural-language facts remain unknown unless a narrow status linkage is explicit.
        if not cc:
            docs,cap,unknown=documents(action['content']);truncated |= cap
            claim_records=[]
            for obj,a,b in docs:
                rr,st=records(obj,action_index,ordinal,span=[a,b],role='assistant_claim');claim_records.extend(rr);all_records.extend(rr)
            for claim in claim_records:
                key=(claim['entity'],claim['field']);prior=self.facts.get(key) if claim['entity'] and '[' not in claim['field'] else None
                if not prior or prior.get('conflicted') or prior['operation_status']=='error':f['claim_unknown']+=1;continue
                match=compatible(claim,prior)
                if match is None:f['claim_unknown']+=1;continue
                f['claim_match' if match else 'claim_conflict']+=1;age=ordinal-prior['visible_at_step'];ages.append(age)
                note('bound_claim_observation',claim,prior,match=match,evidence_age=age)
            if not claim_records:f['claim_unknown']+=1
            if re.search(r'\b(?:completed|successfully|done|updated|cancelled|canceled|confirmed)\b',action['content'],re.I):
                linked=None
                for op in reversed(self.operations[-RULES['max_operations']:]):
                    if op['visible_at_step']>=ordinal:continue
                    verbs=[w for w in op['name'].lower().split('_') if len(w)>3 and w not in {'details','status','process','execute'}]
                    mentioned=any(re.search(r'(?<!\w)'+re.escape(str(v))+r'(?!\w)',action['content']) for v in op['anchors'].values())
                    if mentioned and any(re.search(r'\b'+re.escape(w)+r'\b',action['content'],re.I) for w in verbs):linked=op;break
                if linked and linked['status'] in ['success','error']:
                    f['completion_status_match' if linked['status']=='success' else 'completion_status_conflict']+=1
                    ages.append(ordinal-linked['visible_at_step']);note('linked_completion_status',linked,{'source_message':action_index,'source_span':[0,len(action['content'])]},status=linked['status'])
                else:f['completion_status_unknown']+=1
        observed_this_step={}
        for r in current_records:
            if not r['entity'] or '[' in r['field'] or r['scalar_type']=='missing':continue
            key=(r['entity'],r['field']);prior=self.facts.get(key);now=observed_this_step.get(key)
            if now and compatible(now,r) is False:
                f['simultaneous_conflict']+=1;r=dict(r,conflicted=True);note('simultaneous_reported_values_conflict',now,r)
            elif prior and prior['visible_at_step']<ordinal and compatible(prior,r) is False:
                f['changed_observation']+=1;note('changed_observation_not_automatic_contradiction',dict(prior,superseded_at_message=r['source_message']),r)
            if now and now.get('conflicted'):r=dict(r,conflicted=True)
            if prior:ages.append(ordinal-prior['visible_at_step'])
            observed_this_step[key]=r;self.facts[key]=copy.deepcopy(r);self.facts.move_to_end(key)
            if len(self.facts)>RULES['max_active_facts']:self.facts.popitem(last=False);truncated=True
        self.operations=self.operations[-RULES['max_operations']:]
        f['older_evidence_references']=sum(a>3 for a in ages);f['evidence_age_mean']=float(np.mean(ages)) if ages else 0;f['evidence_age_max']=max(ages,default=0)
        f['bound_entities']=len({r['entity'] for r in all_records if r['entity']});f['field_records']=len(all_records)
        f['unresolved_messages']=unresolved;f['truncated']=int(truncated)
        applicable=['schema_applicable','argument_result_id_match','argument_result_id_conflict','request_argument_id_match','request_argument_id_conflict','argument_result_value_match','argument_result_value_conflict','claim_match','claim_conflict','completion_status_match','completion_status_conflict']
        f['relation_applicable']=int(any(f[k] for k in applicable))
        instruction='\n'.join(messages[i]['content'] for i in instruction_indices);observation='\n'.join(messages[i]['content'] for i in tool_indices)
        bounded=lambda t:t[:RULES['max_scan_chars']]
        words=lambda t:len(re.findall(r'\w+',bounded(t)))
        numbers=lambda t:len(re.findall(r'(?<!\w)[+-]?\d+(?:\.\d+)?',bounded(t)))
        types=[r['scalar_type'] for r in all_records]
        control=[ordinal,len(instruction),len(action['content']),len(observation),self.prior_obs_chars,
            sum(messages[i]['role']=='user' for i in instruction_indices),len(tool_indices),self.prior_tools,
            len(action.get('tool_calls',[])),len(cc),argument_keys,words(instruction),words(action['content']),words(observation),
            numbers(action['content']),numbers(observation),numbers(instruction),f['operation_error'],f['operation_success'],
            self.prior_errors,self.prior_success,len(all_records),types.count('string'),types.count('number'),types.count('boolean'),types.count('missing'),
            sum(not r['entity'] for r in all_records),unresolved,int(truncated),int(not tool_indices),int(new_users>0),
            len(re.findall(r'\b(?:completed|successfully|done|updated|cancelled|canceled|confirmed)\b',action['content'],re.I))]
        self.prior_obs_chars+=len(observation);self.prior_tools+=len(tool_indices);self.prior_errors+=f['operation_error'];self.prior_success+=f['operation_success']
        assert len(control)==len(NAMES)==32
        assert all(r['source_message']<=max([action_index]+tool_indices) for r in all_records)
        return {'features':f,'control':dict(zip(CONTROL_NAMES,control)),'support':support,'records':all_records,
                'support_cap_reached':len(support)==RULES['max_support_events'],
                'limitations':'Reported tool facts only; unknown linkage and unstructured claims are not contradictions. Changed observations need not be errors. Schema requirements are read only from visible instructions.'}

def build():
    ex,_,_=dataset();ROOT.mkdir(parents=True,exist_ok=True);manifest=OUT/'relation_rules_manifest.json'
    signature={'rules':RULES,'feature_names':NAMES,'control_names':CONTROL_NAMES,'extractor_sha256':sha256(Path(__file__)),
               'fit_on_labels':False,'frozen_before_feature_experiments':True,'original_test_used':False}
    if manifest.exists():assert json.loads(manifest.read_text())==signature,'Version changed after extraction freeze'
    else:write_json(manifest,signature);event('relation_rules','frozen',manifest_sha256=sha256(manifest))
    if (ROOT/'features.npz').exists():print('Existing frozen relation features retained');return
    bytraj={}
    for i,e in enumerate(ex):bytraj.setdefault(e['trajectory_id'],[]).append((i,e))
    rel=np.zeros((len(ex),32),np.float32);ctrl=rel.copy();summary=[];start=time.perf_counter()
    with (ROOT/'support_records.jsonl').open('w') as supportfile:
        for row in authorized_rows(ex):
            extractor=Extractor();tid=trajectory_id(row)
            for i,e in sorted(bytraj[tid],key=lambda x:x[1]['step_index']):
                r=extractor.step(row['messages'],e['message_index'],e['tool_message_indices'],e['instruction_message_indices'],e['step_index'])
                rel[i]=np.log1p([r['features'][k] for k in NAMES]);ctrl[i]=np.log1p([r['control'][k] for k in CONTROL_NAMES])
                record={'example_id':e['example_id'],'trajectory_id':tid,'group':e['leakage_group_id'],'domain':e['domain'],**r}
                supportfile.write(json.dumps(record,ensure_ascii=False)+'\n')
                summary.append({'example_id':e['example_id'],'domain':e['domain'],'group':e['leakage_group_id'],**r['features']})
    np.savez_compressed(ROOT/'features.npz',relations=rel,nonrelational=ctrl,example_ids=np.array([e['example_id'] for e in ex]))
    pd.DataFrame(summary).to_csv(OUT/'relation_coverage_examples.csv',index=False)
    coverage=[]
    for domain,frame in pd.DataFrame(summary).groupby('domain'):
        coverage.append({'domain':domain,'steps':len(frame),'groups':frame.group.nunique(),'applicable_steps':int(frame.relation_applicable.sum()),
            'applicable_fraction':float(frame.relation_applicable.mean()),'schema_applicable_steps':int((frame.schema_applicable>0).sum()),
            'bound_value_or_claim_comparison_steps':int(((frame.argument_result_value_match+frame.argument_result_value_conflict+frame.claim_match+frame.claim_conflict)>0).sum()),
            'status_claim_comparison_steps':int(((frame.completion_status_match+frame.completion_status_conflict)>0).sum()),
            'truncated_steps':int(frame.truncated.sum()),'unresolved_steps':int((frame.unresolved_messages>0).sum())})
    pd.DataFrame(coverage).to_csv(OUT/'relation_coverage.csv',index=False)
    write_json(OUT/'relation_build.json',{'seconds':time.perf_counter()-start,'n':len(ex),'features_sha256':sha256(ROOT/'features.npz'),
        'support_records':str(ROOT/'support_records.jsonl'),'rule_manifest_sha256':sha256(manifest),'original_test_used':False,
        'coverage_note':'Includes authorized train/dev, without label use. Unsupported cases remain in every fit/evaluation. Values are log1p counts/ages; scalers are fitted separately inside each fitting partition.'})
    event('relations','extracted',n=len(ex),seconds=time.perf_counter()-start);print(pd.DataFrame(coverage).to_string(index=False))

if __name__=='__main__':build()
