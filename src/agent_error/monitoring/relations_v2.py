"""Audit-only event-aware records. This module is never imported by classifiers.

Conservative comparability: identity agreement does not establish event identity.
Occurrence paths preserve provenance but never make different events comparable.
No record is overwritten or merged; bounded latest-record indexes are only search
indexes. Claims/requests never enter the observed-fact index.
"""
from __future__ import annotations
import json,re
from collections import OrderedDict
from agent_error.episodes.relations import documents,identifier,scalar_type,explicit_status,calls

RULES={'version':'event_relations_v2','max_records_per_message':512,'max_active_keys':4096,
       'max_depth':12,'max_scalar_chars':256,'max_comparisons_per_step':64,
       'parser':'unchanged bounded v1 JSON/whitelisted literals; no execution',
       'event_keys':['event_id','transaction_id','transaction_number','ledger_entry_id','payment_event_id'],
       'time_keys':['timestamp','updated_at','effective_at','event_time','version'],
       'numeric_comparability':'requires matching explicit units',
       'different_values':'conflict only with same established event/state and same explicit time/version',
       'classifier_use':False}
EVENT_KEYS=set(RULES['event_keys']);TIME_KEYS=set(RULES['time_keys'])

def typed(v):return [scalar_type(v),v]
def serial(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'),sort_keys=True)

def records(obj,*,message,ordinal,role,span=None,path='$',namespace='visible_trajectory'):
    result=[];status={'truncated':False,'unresolved':0}
    def walk(value,p,owners=(),event=None,when=None,unit=None,op='unknown',field='',depth=0):
        if len(result)>=RULES['max_records_per_message'] or depth>RULES['max_depth']:
            status['truncated']=True;return
        if isinstance(value,dict):
            ids=[(k,v) for k,v in value.items() if identifier(k) and k not in EVENT_KEYS and type(v) in [str,int] and len(str(v))<=256]
            # Several IDs in one object do not establish a unique owner.
            owner=ids[0] if len(ids)==1 else None
            if owner and (not owners or owners[-1]!=owner):owners=(*owners,owner);field=''
            if len(ids)>1:owners=();status['unresolved']+=1
            ev=[(k,v) for k,v in value.items() if k in EVENT_KEYS and type(v) in [str,int]]
            if len(ev)==1:event=ev[0]
            elif len(ev)>1:event=None;status['unresolved']+=1
            times=[(k,typed(v)) for k,v in value.items() if k in TIME_KEYS and type(v) in [str,int,float]]
            if len(times)==1:when=times[0]
            elif len(times)>1:when=None;status['unresolved']+=1
            own_unit=value.get('unit',value.get('currency'))
            if isinstance(own_unit,str):unit=own_unit
            st=explicit_status(value)
            if st!='unknown':op=st
            for k,v in value.items():
                if not isinstance(k,str):status['unresolved']+=1;continue
                walk(v,p+'.'+k,owners,event,when,unit,op,k if not field else field+'.'+k,depth+1)
        elif isinstance(value,list):
            for i,v in enumerate(value):
                if len(result)>=RULES['max_records_per_message']:status['truncated']=True;break
                # New occurrence in an event list does not inherit an enclosing event ID.
                walk(v,f'{p}[{i}]',owners,None,None,unit,op,field,depth+1)
        else:
            typ=scalar_type(value)
            if typ=='unsupported' or isinstance(value,str) and len(value)>RULES['max_scalar_chars']:
                status['unresolved']+=1;return
            owner_key=serial([namespace,[[k,typed(v)] for k,v in owners]]) if owners else None
            event_key=serial([namespace,owner_key,event[0],typed(event[1])]) if event else None
            result.append({'entity_id':owner_key,'event_id':event_key,'event_id_or_scope':event_key or f'occurrence:{message}:{p}',
                'event_identity_established':event is not None,'field':field,'typed_value':{'type':typ,'value':value},
                'unit':unit if typ=='number' else None,'operation_status':op,'time_or_order':when,
                'source_message':message,'source_path':p,'source_span':span,'visible_at_step':ordinal,
                'source_role':role,'namespace':namespace,'occurrence_id':f'{message}:{p}',
                'identity_field':identifier(field.split('.')[-1])})
    walk(obj,path)
    return result,status

def compare(a,b):
    def result(kind,reason):return {'judgment':kind,'reason':reason,'left':a,'right':b}
    if a['field']!=b['field']:return result('unknown','different fields')
    if a['entity_id'] is None or a['entity_id']!=b['entity_id']:return result('unknown','entity linkage unresolved or different namespace')
    ta,tb=a['typed_value'],b['typed_value']
    if ta['type']=='missing' or ta['type']!=tb['type']:return result('unknown','missing or incompatible typed value')
    # Explicitly scoped identity-token agreement is weaker than event/value agreement.
    if a['identity_field'] and b['identity_field'] and ta==tb:
        return result('match','identity token agrees; does not establish same event')
    if a['event_id'] and b['event_id']:
        if a['event_id']!=b['event_id']:return result('unknown','distinct explicit events')
    elif not (a['event_id'] is None and b['event_id'] is None and a['time_or_order'] is not None and b['time_or_order'] is not None):
        return result('unknown','unresolved event/state identity; occurrence path is not event identity')
    if ta['type']=='number' and (a['unit'] is None or b['unit'] is None):return result('unknown','missing explicit unit')
    if a['unit']!=b['unit']:return result('unknown','incompatible units')
    if a['time_or_order'] is not None and b['time_or_order'] is not None and a['time_or_order']!=b['time_or_order']:
        return result('unknown','different explicit times/versions: possible legitimate update or historical state')
    if ta==tb:return result('match','same established event/state and compatible value; snapshots retained separately')
    if a['time_or_order'] is None or b['time_or_order'] is None:
        return result('unknown','different values but temporal comparability unresolved')
    if a['source_role']=='request' or b['source_role']=='request':return result('unknown','requested change is not an observation')
    return result('conflict','different values for same established event/state, field, type, unit and explicit time/version')

class EventExtractor:
    def __init__(self,namespace='visible_trajectory'):
        self.namespace=namespace;self.facts=OrderedDict();self.event_facts=OrderedDict();self.instructions=set()
    def step(self,messages,action_index,tool_indices,instruction_indices,ordinal):
        assert messages[action_index]['role']=='assistant'
        assert all(i<action_index and messages[i]['role'] in ['system','user'] for i in instruction_indices)
        assert all(i>action_index and messages[i]['role']=='tool' for i in tool_indices)
        if tool_indices:assert tool_indices==list(range(action_index+1,action_index+1+len(tool_indices)))
        rr=[];comparisons=[];caps=False;unknown=0;message_counts={};documents_seen=0
        def parse(mi,role):
            nonlocal caps,unknown,documents_seen
            docs,cap,unresolved=documents(messages[mi].get('content',''));caps|=cap;unknown+=int(unresolved)
            docs=list(docs)
            if role=='claim':
                for call in calls(messages[mi]):
                    if isinstance(call['arguments'],(dict,list)):docs.append((call['arguments'],None,None,call['source_path']))
            for doc in docs:
                obj,a,b=doc[:3];path=doc[3] if len(doc)==4 else '$';source_role='request' if len(doc)==4 else role
                r,st=records(obj,message=mi,ordinal=ordinal,role=source_role,span=[a,b] if a is not None else None,path=path,namespace=self.namespace)
                remaining=max(0,RULES['max_records_per_message']-message_counts.get(mi,0))
                if len(r)>remaining:caps=True
                r=r[:remaining];message_counts[mi]=message_counts.get(mi,0)+len(r);rr.extend(r)
                caps|=st['truncated'];unknown+=st['unresolved'];documents_seen+=1
        for mi in instruction_indices:
            if mi not in self.instructions:
                self.instructions.add(mi);parse(mi,'request' if messages[mi]['role']=='user' else 'policy')
        parse(action_index,'claim')
        for mi in tool_indices:parse(mi,'observation')
        for r in rr:
            if r['entity_id'] is None:continue
            key=(r['entity_id'],r['field'])
            # O(records), bounded index: latest occurrence is a comparison candidate,
            # not a verified merged fact. Distinct events produce unknown, never conflict.
            event_key=(r['entity_id'],r['event_id'],r['field'])
            previous=self.event_facts.get(event_key) if r['event_id'] else None
            if previous is None:previous=self.facts.get(key)
            if previous is not None and len(comparisons)<RULES['max_comparisons_per_step']:
                comparisons.append(compare(previous,r))
            if r['source_role']=='observation':
                self.facts[key]=r;self.facts.move_to_end(key)
                if r['event_id']:
                    self.event_facts[event_key]=r;self.event_facts.move_to_end(event_key)
                    if len(self.event_facts)>RULES['max_active_keys']:self.event_facts.popitem(last=False);caps=True
                if len(self.facts)>RULES['max_active_keys']:self.facts.popitem(last=False);caps=True
        return {'version':RULES['version'],'records':rr,'comparisons':comparisons,'truncated':bool(caps),
            'unresolved':unknown,'parsed_documents':documents_seen,'comparison_cap_reached':len(comparisons)==RULES['max_comparisons_per_step'],
            'counts':{k:sum(c['judgment']==k for c in comparisons) for k in ['match','conflict','unknown']},
            'limitation':'Audit proposals only; unstructured claims and many ambiguous identities remain unsupported; no classifier uses v2.'}
