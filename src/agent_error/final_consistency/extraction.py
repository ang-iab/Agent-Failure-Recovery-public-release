"""Label-free, bounded checks with explicit unknowns and source provenance.

Reuse the existing safe literal parser, not the previous relation feature logic.
No external schemas, gold labels, outcomes, or event-boundary oracle are inputs.
"""
from __future__ import annotations
import json
import re
from collections import deque
from functools import lru_cache
from agent_error.episodes.relations import calls, documents, parse_data, explicit_status

RULES={
    'version':'visible_required_attempt_comparison_v1','history_steps':3,
    'schema_roles':['system','user'],'schema_subset':'explicit object/dict required string keys; no conditional/reference semantics',
    'revision_subset':'single-call current/prior blocks only; same visible user segment; associated results',
    'max_schema_chars':262144,'max_action_chars':262144,'max_calls':32,
    'read_prefixes':['get','list','read','find','search','query','check','fetch','lookup','inspect','describe','resolve','browse','open','show'],
    'target_keys':['id','url','uri','path','filename','file_path','directory','folder','origin','destination','travel_from','travel_to','date','travel_date','location'],
    'operation_event_keys':['transaction_id','event_id','operation_id','request_id','refund_id'],
    'malformed_retry':'adjacent single-call read attempt; structured prior error; identical normalized argument token sequence',
    'no_schema_from_assistant_or_tool_text':True,'no_prior_labels':True,
}
SCHEMA_NAMES=['available_calls','violation_calls','missing_required_keys','satisfied_calls',
              'unavailable_calls','explicit_required_keys','supplied_keys','total_calls']
META_NAMES=['paired','age','previous_result_present','current_result_present','previous_error',
            'previous_success','current_error','current_success','previous_arguments_parsed',
            'current_arguments_parsed','arguments_changed','key_count_change']
CONTROL_SCHEMA_NAMES=['available_calls','total_calls','explicit_required_keys','supplied_keys',
                      'current_result_count','current_structured_error','current_structured_success','current_arguments_parsed']
COMPLEX={'allOf','anyOf','oneOf','if','then','else','dependentRequired','dependencies','$ref','$dynamicRef','not'}

def serial(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def typed_equal(a,b):
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(typed_equal(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(typed_equal(x,y) for x,y in zip(a,b))
    return a==b

def walk_schemas(obj,path='$'):
    if isinstance(obj,dict):
        if isinstance(obj.get('name'),str) and isinstance(obj.get('parameters'),dict):
            yield obj['name'],obj['parameters'],path+'.parameters'
        for k,v in obj.items():
            if isinstance(v,(dict,list)):yield from walk_schemas(v,path+'.'+str(k))
    elif isinstance(obj,list):
        for i,v in enumerate(obj):yield from walk_schemas(v,f'{path}[{i}]')

@lru_cache(maxsize=512)
def visible_schemas(text):
    if len(text)>RULES['max_schema_chars']:return [],True
    docs,cap,_=documents(text);found=[]
    for obj,start,end in docs:
        for name,params,path in walk_schemas(obj):
            required=params.get('required')
            valid=(params.get('type') in ('object','dict') and isinstance(required,list)
                   and all(isinstance(k,str) for k in required) and len(required)==len(set(required))
                   and not (COMPLEX & params.keys()))
            found.append({'name':name,'required':required if valid else None,'supported':valid,
                          'source_path':path+'.required','source_span':[start,end],
                          'span_scope':'enclosing visible literal document; source_path identifies schema node',
                          'reason':'explicit required keys' if valid else 'unsupported or absent explicit required semantics'})
    return found,cap

def parse_calls(message,mi):
    text=message.get('content','')
    if not isinstance(text,str):return [],True
    if len(text)>RULES['max_action_chars']:return [],True
    cc=calls(message);truncated=len(cc)>RULES['max_calls'];cc=cc[:RULES['max_calls']]
    for i,c in enumerate(cc):
        raw=c['arguments']
        native=message.get('tool_calls',[])
        if native and i<len(native):raw=native[i].get('function',{}).get('arguments')
        c['raw_arguments']=raw
        if isinstance(c['arguments'],str):
            try:c['arguments']=parse_data(c['arguments'])
            except (ValueError,SyntaxError,TypeError,RecursionError):c['arguments']=None
        if not isinstance(c['arguments'],dict):c['arguments']=None
        c['source_message']=mi;c['source_span']=[0,len(text)] if not native else None
    return cc,truncated

def associate(cc,messages,tool_indices):
    """IDs dominate. Never bind parallel outputs by position or by invented tags."""
    mapped=[[] for _ in cc];unassigned=[]
    for mi in tool_indices:
        m=messages[mi]
        if m.get('role')!='tool':unassigned.append(mi);continue
        cid=m.get('tool_call_id');name=m.get('name')
        if cid:
            candidates=[i for i,c in enumerate(cc) if c.get('call_id')==cid]
        elif len(cc)==1 and len(tool_indices)==1 and (not name or name==cc[0]['name']):
            candidates=[0]
        else:candidates=[]
        if len(candidates)==1:mapped[candidates[0]].append(mi)
        else:unassigned.append(mi)
    return mapped,unassigned

def status(messages,indices):
    values=[]
    for mi in indices:
        text=messages[mi].get('content','')
        if not isinstance(text,str) or len(text)>262144:continue
        try:obj=parse_data(text.strip())
        except (ValueError,SyntaxError,TypeError,RecursionError):continue
        # Only actual top-level structured tool-return fields, never free prose.
        value=explicit_status(obj)
        if value!='unknown':values.append(value)
    return values[0] if values and len(set(values))==1 else 'unknown'

def arguments_tokens(value):
    text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False) if value is not None else ''
    return re.findall(r'\w+',text.replace('\\','').casefold())

def read_only_name(name):
    return bool(re.match(r'^(?:'+ '|'.join(RULES['read_prefixes']) + r')(?:_|[A-Z]|$)',name))

def targets(args):
    return {k:v for k,v in args.items() if k.lower() in RULES['target_keys'] or k.lower().endswith(('_id','_number'))}

def relevant(previous,current,age):
    """Return evidence for association, not a declaration of progress/recovery."""
    a,b=previous['call'],current['call']
    if a['name']!=b['name']:return None
    if previous['user_boundary']!=current['user_boundary']:return None
    aa,bb=a['arguments'],b['arguments'];is_read=read_only_name(a['name'])
    if not is_read:
        if not isinstance(aa,dict) or not isinstance(bb,dict):return None
        common=[k for k in RULES['operation_event_keys'] if k in aa and k in bb and typed_equal(aa[k],bb[k])]
        if not common:return None
    if isinstance(aa,dict) and isinstance(bb,dict):
        ta,tb=targets(aa),targets(bb)
        if ta.keys()!=tb.keys() or any(not typed_equal(ta[k],tb[k]) for k in ta):return None
        if typed_equal(aa,bb):return 'identical_typed_arguments'
        # Without an established target, two different searches are not assumed linked.
        strong=[k for k in ta if k.lower() not in ('customer_id','user_id','account_id','payment_id','payment_method_id','card_id','access_token')]
        if strong:return 'same_explicit_target_changed_arguments'
    # Narrow syntax-retry pairing when the malformed prior payload has the same tokens.
    if is_read and age==1 and previous['status']=='error' and aa is None and isinstance(bb,dict):
        left,right=arguments_tokens(a['raw_arguments']),arguments_tokens(b['raw_arguments'])
        if left and left==right:return 'same_payload_after_structured_parameter_error'
    return None

class Extractor:
    def __init__(self):
        self.schemas={};self.instructions=set();self.past=deque(maxlen=RULES['history_steps']);self.user_boundary=None

    def step(self,messages,action_index,tool_indices,instruction_indices,ordinal):
        assert messages[action_index]['role']=='assistant'
        assert all(i<action_index for i in instruction_indices)
        assert all(i>action_index and messages[i]['role']=='tool' for i in tool_indices)
        cap=False
        for mi in sorted(instruction_indices):
            if mi in self.instructions:continue
            self.instructions.add(mi);m=messages[mi]
            if m['role']=='user':self.user_boundary=mi
            if m['role'] not in RULES['schema_roles']:continue
            found,capped=visible_schemas(m.get('content',''));cap|=capped
            grouped={}
            for s in found:grouped.setdefault(s['name'],[]).append(s)
            for name,items in grouped.items():
                unique={serial(s['required']) for s in items}
                spec=dict(items[0],source_message=mi,source_role=m['role'])
                if len(unique)>1:spec.update(supported=False,required=None,reason='conflicting same-message declarations')
                self.schemas[name]=spec
        cc,capped=parse_calls(messages[action_index],action_index);cap|=capped
        bound,unassigned=associate(cc,messages,tool_indices);checks=[]
        sf=[0.]*8;sf[7]=len(cc)
        for call in cc:
            spec=self.schemas.get(call['name']);args=call['arguments'];sf[6]+=len(args) if isinstance(args,dict) else 0
            c={'call':call,'schema':spec,'status':'unavailable','missing_required':[],
               'reason':'no supported visible schema or unparsed current arguments'}
            if spec and spec['supported'] and isinstance(args,dict):
                missing=[k for k in spec['required'] if k not in args]
                c.update(status='violation' if missing else 'nonviolation',missing_required=missing,reason='required-key presence only')
                sf[0]+=1;sf[1]+=bool(missing);sf[2]+=len(missing);sf[3]+=not missing;sf[5]+=len(spec['required'])
            else:sf[4]+=1
            checks.append(c)
        cur_status=status(messages,tool_indices)
        cf=[sf[0],len(cc),sf[5],sf[6],len(tool_indices),int(cur_status=='error'),int(cur_status=='success'),sum(c['arguments'] is not None for c in cc)]
        pair=None;reason='no parsed single call';current=None
        if len(cc)==1:
            if unassigned:reason='current result association ambiguous'
            else:
                current={'call':cc[0],'result_messages':bound[0],'status':status(messages,bound[0]),
                         'user_boundary':self.user_boundary,'ordinal':ordinal,'action_message':action_index}
                reason='no unambiguous related attempt in preceding three assistant steps'
                for previous in reversed(self.past):
                    age=ordinal-previous['ordinal']
                    if age>RULES['history_steps']:continue
                    if previous.get('call') is None:continue
                    kind=relevant(previous,current,age)
                    if kind:
                        pair={'previous':previous,'current':current,'age':age,'association_rule':kind}
                        break
        elif len(cc)>1:reason='parallel-call step: no uniquely bound whole-step representation'
        meta=[0.]*12
        if pair:
            p=pair['previous'];c=pair['current'];aa=p['call']['arguments'];bb=c['call']['arguments']
            meta=[1,pair['age'],bool(p['result_messages']),bool(c['result_messages']),p['status']=='error',p['status']=='success',
                  c['status']=='error',c['status']=='success',aa is not None,bb is not None,
                  not typed_equal(aa,bb),(len(bb) if bb else 0)-(len(aa) if aa else 0)]
        # Record unavailable blocks too so ordinal history boundaries never compress.
        self.past.append(current or {'call':None,'ordinal':ordinal})
        return {'version':RULES['version'],'schema_features':sf,'control_schema_features':cf,
                'revision_metadata':[float(x) for x in meta],'schema_available':bool(sf[0]),
                'schema_violation':bool(sf[1]),'revision_available':pair is not None,
                'schema_checks':checks,'pair':pair,'pair_unavailable_reason':None if pair else reason,
                'unassigned_tool_messages':unassigned,'capped':bool(cap),
                'visible_at_step':ordinal,'action_message':action_index,'tool_messages':list(tool_indices),
                'instruction_messages':list(instruction_indices),'user_boundary':self.user_boundary}
