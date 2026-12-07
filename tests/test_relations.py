import copy,json
import numpy as np
import pytest
from agent_error.episodes.relations import Extractor,records,parse_data,documents,calls,compatible,RULES,NAMES

def action(arguments,name='update_record'):
    return {'role':'assistant','content':'','tool_calls':[{'id':'c','function':{'name':name,'arguments':json.dumps(arguments)}}]}

def tool(value):return {'role':'tool','content':json.dumps(value),'tool_call_id':'c'}

def run(arguments,observation,policy='',request=''):
    m=[{'role':'system','content':policy},{'role':'user','content':request},action(arguments),tool(observation)]
    return Extractor().step(m,2,[3],[0,1],0)

def test_entity_field_binding_preserves_associations():
    r=run({'id':'A','price':10},[{'id':'A','price':10},{'id':'B','price':20}])
    assert r['features']['argument_result_value_match']==1
    assert r['features']['argument_result_value_conflict']==0
    support=next(e for e in r['support'] if e['kind']=='bound_argument_result_value')
    assert support['right']['source_path']=='$[0].price'
    assert support['right']['entity']==support['left']['entity']

def test_unknown_is_not_contradiction_or_request_fact():
    r=run({'id':'A','price':10},{'id':'A'})
    assert r['features']['argument_result_unknown']==1 and not r['features']['argument_result_value_conflict']
    m=[{'role':'user','content':'{"id":"A","price":10}'},{'role':'assistant','content':'{"id":"A","price":10}'}]
    r=Extractor().step(m,1,[],[0],0)
    assert r['features']['claim_unknown']>0 and not r['features']['claim_match']
    assert not r['features']['claim_conflict']

def test_leading_zero_identifier_and_units():
    a,_=records({'id':'0007','value':3,'unit':'kg'},0,0)
    b,_=records({'id':'0007','value':3000,'unit':'g'},1,1)
    av=next(r for r in a if r['field']=='value');bv=next(r for r in b if r['field']=='value')
    assert '0007' in av['entity'] and compatible(av,bv) is None
    assert next(r for r in a if r['field']=='id')['scalar_type']=='string'
    r=run({'id':'0007'},{'id':'7'})
    assert r['features']['argument_result_id_conflict']==1

def test_visible_schema_only_and_safe_literal_parser():
    policy="Visible functions: [{'name':'update_record','parameters':{'type':'dict','properties':{'id':{'type':'string'},'value':{'type':'number','enum':[1,2]}},'required':['id','value']}}]"
    r=run({'id':'A','value':'three'},{'id':'A'},policy)
    assert r['features']['schema_applicable']==1
    assert r['features']['schema_type_conflict']==1 and r['features']['schema_enum_conflict']==1
    for text in ['__import__("os").system("touch bad")','1+2','{"x": some_name}']:
        with pytest.raises((ValueError,SyntaxError)):parse_data(text)
    assert parse_data("{'id':'0007','active':True}")['id']=='0007'

def test_conflicting_updates_stale_records_and_prefix_invariance():
    m=[action({'id':'A'}),tool({'id':'A','price':10}),action({'id':'A'}),
       tool({'id':'A','price':12}),tool({'id':'A','price':13}),tool({'id':'A','price':13}),
       {'role':'assistant','content':'{"id":"A","price":13}'}]
    e=Extractor();early=e.step(m,0,[1],[],0);saved=copy.deepcopy(early)
    later=e.step(m,2,[3,4,5],[],1)
    assert later['features']['simultaneous_conflict']>=1 and later['features']['changed_observation']>=1
    assert e.step(m,6,[],[],2)['features']['claim_unknown']>=1
    assert early==saved
    prefix=Extractor().step(m[:2],0,[1],[],0)
    assert prefix==early
    assert any('superseded_at_message' in s.get('left',{}) for s in later['support'])

def test_status_claim_requires_explicit_link_and_latest_status():
    m=[action({'record_id':'Z'}),tool({'error':'Update failed'}),
       {'role':'assistant','content':'The record Z was successfully updated.'},
       action({'record_id':'Z'}),tool({'success':True}),
       {'role':'assistant','content':'The record Z was successfully updated.'}]
    e=Extractor();e.step(m,0,[1],[],0)
    assert e.step(m,2,[],[],1)['features']['completion_status_conflict']==1
    e.step(m,3,[4],[],2)
    assert e.step(m,5,[],[],3)['features']['completion_status_match']==1
    m[2]['content']='Something was done.';e=Extractor();e.step(m,0,[1],[],0)
    assert e.step(m,2,[],[],1)['features']['completion_status_conflict']==0

def test_large_record_streaming_and_source_spans():
    text=json.dumps([{'id':f'{i:06d}','value':i} for i in range(12000)])
    docs,truncated,unknown=documents(text)
    assert truncated and not unknown and len(docs)<=RULES['max_documents']
    for obj,a,b in docs[:5]:assert parse_data(text[a:b])==obj
    rr,state=records([{'id':str(i),'value':i} for i in range(2000)],2,0)
    assert len(rr)<=RULES['max_records_per_message'] and state['truncated']

def test_missing_responses_excluded_fields_and_key_order():
    raw={'question':'HIDDEN_VALUE','step_labels':{'1':-1},'tools':[{'name':'fake'}],
         'messages':[{'role':'user','content':'visible request'},action({'id':'A','value':2})]}
    r=Extractor().step(raw['messages'],1,[],[0],0)
    assert 'HIDDEN_VALUE' not in json.dumps(r) and r['control']['empty_observation']==1
    assert r['features']['schema_unknown']==1 and not r['features']['schema_missing']
    a=run({'id':'A','value':2},{'id':'A','value':2})
    b=run({'value':2,'id':'A'},{'value':2,'id':'A'})
    assert a['features']==b['features']
    assert len(NAMES)==32 and all(np.isfinite(list(a['features'].values())))

def test_textual_calls_are_parsed_not_executed():
    r=calls({'role':'assistant','content':'[update_record(id="0007", value=2)]'})
    assert r[0]['arguments']=={'id':'0007','value':2}
    assert not calls({'role':'assistant','content':'[update_record(id=__import__("os"))]'})
