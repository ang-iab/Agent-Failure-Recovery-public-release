import copy
import json
import numpy as np
import pytest
from agent_error.final_consistency.extraction import Extractor, associate, typed_equal

def call(name='search',args=None,cid='c'):
    return {'role':'assistant','content':'','tool_calls':[{'id':cid,'function':{'name':name,'arguments':json.dumps(args or {'query':'a'})}}]}

def tool(content='{}',cid='c'):
    return {'role':'tool','content':content,'tool_call_id':cid}

def schema(required=None,**extra):
    return {'role':'system','content':json.dumps([{'name':'search','parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query'] if required is None else required,**extra}}])}

def test_explicit_required_keys_unknown_and_supported_nonviolation():
    for instructions,expected in [(schema(),'violation'),(schema([]),'nonviolation'),({'role':'system','content':'search is useful'},'unavailable'),(schema(anyOf=[{}]),'unavailable')]:
        messages=[instructions,call(args={'q':'x'}),tool('{"success":true}')]
        r=Extractor().step(messages,1,[2],[0],0)
        assert r['schema_checks'][0]['status']==expected
        if expected!='unavailable':
            s=r['schema_checks'][0]['schema'];a,b=s['source_span']
            assert messages[0]['content'][a:b].startswith('[') and s['source_message']==0
        assert r['revision_available'] is False
    messages=[schema(),call(args={'query':'x'}),tool('{"error":"failed"}')]
    assert Extractor().step(messages,1,[2],[0],0)['schema_checks'][0]['status']=='nonviolation'

def test_hidden_schema_and_fictional_observation_not_used():
    messages=[{'role':'system','content':'plain','tools':[schema()]},call(args={'q':'x'}),tool('{}')]
    assert not Extractor().step(messages,1,[2],[0],0)['schema_available']
    messages[1]['content']='<tool_response>{"success":true}</tool_response>'
    r=Extractor().step(messages,1,[],[0],0)
    assert r['control_schema_features'][6]==0

def test_parallel_call_response_identifiers_and_no_pooled_pair():
    m=call();m['tool_calls'].append(call(cid='d')['tool_calls'][0])
    messages=[schema(),m,tool('{"ok":1}','d'),tool('{"ok":2}','c'),call(cid='e'),tool('{}','e')]
    from agent_error.final_consistency.extraction import parse_calls
    cc,_=parse_calls(m,1);mapped,unknown=associate(cc,messages,[2,3]);assert mapped==[[3],[2]] and not unknown
    ex=Extractor();a=ex.step(messages,1,[2,3],[0],0);b=ex.step(messages,4,[5],[0],1)
    assert not a['revision_available'] and not b['revision_available']
    messages[2]['tool_call_id']='missing'
    assert associate(cc,messages,[2,3])[1]==[2]

def sequence(name='search',first=None,second=None,change=False):
    m=[schema(),{'role':'user','content':'visible request'},call(name,first,'a'),tool('{"error":"bad parameters"}','a')]
    if change:m.append({'role':'user','content':'different request'})
    a=len(m);m += [call(name,second,'b'),tool('{"success":true}','b')]
    e=Extractor();e.step(m,2,[3],[0,1],0)
    return e.step(m,a,[a+1],[0,1]+([4] if change else []),1)

def test_pair_target_binding_request_changes_and_unrelated_events():
    assert sequence(first={'order_id':'001','verbose':False},second={'order_id':'001','verbose':True})['revision_available']
    assert not sequence(first={'order_id':'001'},second={'order_id':'1'})['revision_available']
    assert not sequence(change=True)['revision_available']
    assert not sequence(name='refund',first={'payment_method_id':'001','amount':2},second={'payment_method_id':'001','amount':3})['revision_available']
    assert not sequence(name='refund',first={'transaction_id':'01'},second={'transaction_id':'02'})['revision_available']
    assert sequence(name='refund',first={'transaction_id':'01','amount':2},second={'transaction_id':'01','amount':3})['revision_available']
    assert not typed_equal('001',1) and not typed_equal(True,1)

def test_format_retry_and_no_inferred_recovered_target():
    m=[{'role':'user','content':'find information'},call(cid='a'),tool('{"error":"parameters empty"}','a'),call(cid='b'),tool('{}','b')]
    m[1]['tool_calls'][0]['function']['arguments']='{"query": "a"' # malformed, same visible payload
    e=Extractor();e.step(m,1,[2],[0],0);r=e.step(m,3,[4],[0],1)
    assert r['revision_available'] and r['pair']['association_rule']=='same_payload_after_structured_parameter_error'
    assert 'recovered' not in r and r['revision_metadata'][7]==0

def test_window_missing_responses_and_future_suffix_invariance():
    m=[schema(),call(cid='a'),call(cid='b')]
    e=Extractor();e.step(m,1,[],[0],0);r=e.step(m,2,[],[0],1)
    assert r['revision_available'] and r['revision_metadata'][2:4]==[0,0]
    future=m+[{'role':'user','content':schema(['new']).get('content')},tool('{"error":"future"}')]
    e2=Extractor();e2.step(future,1,[],[0],0)
    assert e2.step(future,2,[],[0],1)==r
    e3=Extractor();e3.step(m,1,[],[0],0)
    for ordinal in [1,2,3]:
        e3.step([schema(),{'role':'assistant','content':'thinking'}],1,[],[0],ordinal)
    assert not e3.step(m,2,[],[0],4)['revision_available']

def test_conflicting_declarations_and_bounded_source():
    a=json.loads(schema(['x'])['content'])[0];b=json.loads(schema(['y'])['content'])[0]
    m=[{'role':'system','content':json.dumps([a,b])},call(),tool()]
    assert not Extractor().step(m,1,[2],[0],0)['schema_available']
    m[0]['content']='x'*262145
    r=Extractor().step(m,1,[2],[0],0);assert r['capped'] and not r['schema_available']

def test_no_labels_or_excluded_fields_in_features():
    m=[schema(),call(),tool()];e=Extractor().step(m,1,[2],[0],0)
    altered=copy.deepcopy(m)
    for x in altered:x.update(label=-1,previous_label=1,question='hidden',evaluation='hidden',outcome='success')
    assert Extractor().step(altered,1,[2],[0],0)==e
def test_nonlinear_mask_initialization_and_gradients():
    import torch
    from agent_error.final_consistency.models import ComparisonWh
    from agent_error.evidence.models import EvidenceModel
    torch.manual_seed(467);base=EvidenceModel('Wh')
    torch.manual_seed(467);model=ComparisonWh('Wh_both');model.eval();base.eval()
    assert all(torch.equal(v,model.backbone.state_dict()[k]) for k,v in base.state_dict().items())
    n=3;memory=[torch.randn(n,1536),torch.randn(n,31,768),torch.zeros(n,31,dtype=torch.long),torch.ones(n,31,dtype=torch.bool),torch.zeros(n,31),torch.zeros(n,31),torch.ones(n,3)]
    extra=[torch.randn(n,8),torch.randn(n,1536),torch.randn(n,1536),torch.randn(n,12),torch.zeros(n,2)]
    assert torch.equal(model(*memory,*extra)[0],base(*memory)[0])
    extra[-1][:]=1;z=model(*memory,*extra)[0];z.square().mean().backward()
    for name in ['schema_head.0.weight','project.0.weight','revision_head.0.weight','backbone.query.0.weight']:
        assert dict(model.named_parameters())[name].grad.norm()>0
    assert z.shape==(3,3)


def test_phase_guard_rejects_before_reading_labels(tmp_path,monkeypatch):
    import agent_error.final_consistency.common as c
    monkeypatch.setattr(c,'OUT',tmp_path)
    data=object.__new__(c.ScopedData)
    import pytest
    with pytest.raises(PermissionError):data.load('outer1','calibration')
    with pytest.raises(PermissionError):data.load('outer1','evaluation')
    with pytest.raises(ValueError):data.load('test','fit')


def test_scaling_uses_only_fitting_and_controls_remove_paired_content(tmp_path,monkeypatch):
    import json
    import numpy as np
    import torch
    import agent_error.final_consistency.models as m
    monkeypatch.setattr(m,'OUT',tmp_path)
    (tmp_path/'feature_manifest.json').write_text(json.dumps({'root':str(tmp_path)}))
    schema=np.ones((4,8),np.float32);schema[2:]=10000
    meta=np.ones((4,12),np.float32);meta[2:]=9000
    np.savez(tmp_path/'features.npz',schema=schema,control_schema=schema,revision_meta=meta,
             previous=np.array([-1,0,-1,2]),availability=np.array([[0,0],[1,1],[0,0],[1,1]],bool))
    u=np.random.default_rng(467).normal(size=(4,2307)).astype(np.float32)
    x=m.FeatureInputs(u,[0,1],'Wh_both',memory=object())
    assert x.scalers['schema'].n_samples_seen_==2
    assert np.all(x.scalers['schema'].mean_==1)
    assert not x.previous[0].any() and torch.equal(x.previous[1],x.current[0])
    counts=m.FeatureInputs(u,[0,1],'Wh_counts',memory=object())
    assert not counts.current.any() and not counts.previous.any()
    assert not counts.metadata[:,10:].any()
    capacity=m.FeatureInputs(u,[0,1],'Wh_capacity',memory=object())
    assert torch.equal(capacity.previous,capacity.current)


@pytest.mark.skipif(not __import__("pathlib").Path("artifacts/representations/405767af62c5b1de294a6463fc59a4bf0a2dc9599376340130e2653784d7443f/train.npz").exists(), reason="Optional authorized train/dev cache is external")
def test_component_splits_and_cache_ids_real_authorized_metadata():
    from agent_error.final_consistency.common import ScopedData
    data=ScopedData();data.validate()
    assert len(data.u)==7186
    # Metadata/embedding IDs only, never original-test rows or labels.
    assert set(data.plans['screen']['selection']).isdisjoint(data.plans['screen']['fit'])
