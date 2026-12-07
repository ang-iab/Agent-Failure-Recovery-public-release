import copy,json,subprocess,sys
import numpy as np
import pytest
import torch
from agent_error.evidence.guard import forbidden_path,load_examples
from agent_error.evidence.memory import select_candidates,chunk_hash,tokenize_message
from agent_error.evidence.models import EvidenceModel
from agent_error.evidence.partitions import split_groups,validate_partition
from agent_error.evidence.alarms import calibrate,monitor
from agent_error.data import render_message,extract_examples


def test_original_test_locked():
    assert forbidden_path('data/processed/test.jsonl')
    assert forbidden_path('artifacts/representations/x/test.npz')
    assert forbidden_path('results/history_models/runs/x/test_predictions.csv')
    assert not forbidden_path('data/raw/gaia_dev/test.jsonl')
    with pytest.raises(ValueError):load_examples('test')
    result=subprocess.run([sys.executable,'-c',"from agent_error.evidence.guard import install_test_lock;install_test_lock();open('data/processed/test.jsonl')"],capture_output=True,text=True)
    assert result.returncode!=0 and 'Original test is locked' in result.stderr

def test_chunk_cache_configuration_invalidates():
    assert chunk_hash([1,2])==chunk_hash([1,2])
    assert chunk_hash([1,2])!=chunk_hash([2,1])
    assert chunk_hash([1,2])!=chunk_hash([1,2],{'version':2})

class Tokenizer:
    def encode(self,text,**kwargs):return list(range(len(text)))

def test_exact_chunk_boundaries_and_empty():
    assert tokenize_message(Tokenizer(),'')==[]
    parts=tokenize_message(Tokenizer(),'x'*765)
    assert [len(x[1]) for x in parts]==[382,382,1]
    assert [p[0] for p in parts]==[0,382,764]
    assert sum([p[1] for p in parts],[])==list(range(765))

def tensors():
    torch.manual_seed(3);n=3
    return [torch.randn(n,1536),torch.randn(n,31,768),torch.zeros(n,31,dtype=torch.long),torch.ones(n,31,dtype=torch.bool),torch.zeros(n,31),torch.zeros(n,31),torch.ones(n,3)]

def test_gated_empty_padding_prefix_independence():
    model=EvidenceModel('Wg',dropout=0).eval();x=tensors();x[3][:,24:]=False
    z,aux=model(*x)
    assert z.shape==(3,3) and torch.equal(z,aux['current_logits']) and not aux['gate'].any()
    x2=[a.clone() for a in x];x2[1][:,24:]=100000
    assert torch.allclose(model(*x2)[0],z)
    # Each prefix gets independent fixed chunks, so future rows/batch padding cannot affect it.
    assert torch.allclose(model(*[a[:1] for a in x])[0],z[:1],atol=1e-6)
    x[3][:]=False;out,_=model(*x);assert torch.isfinite(out).all()

def test_gradients_reach_attention_and_gate():
    m=EvidenceModel('Wg',dropout=0);x=tensors();x[4][:,24:]=2
    z,_=m(*x);z.square().mean().backward()
    for name in ['query.0.weight','chunk.0.weight','history_query.weight','gate.weight','correction.0.weight']:
        assert dict(m.named_parameters())[name].grad.norm()>0

def test_current_slots_not_displaced_by_history():
    v=np.eye(768,dtype=np.float32);r=[dict(chunk_id=i,role=role,age=age) for i,(role,age) in enumerate([(1,0),(2,0),(0,0)]+[(1,1)]*40)]
    c,h=select_candidates(r,set(),v[0],v,[set()]*768)
    assert {x['role'] for x in c}=={0,1,2} and len(h)==7 and all(x['age']>0 for x in h)

def test_group_disjoint_inner_calibration():
    ex=[dict(leakage_group_id=f'g{i//5}',task_id=f't{i//5}',domain='x') for i in range(100)]
    p=split_groups(ex,range(100),947);validate_partition(ex,p)
    assert sum(map(len,p.values()))==100 and len(p['calibration'])==15
    bad=copy.deepcopy(p);bad['fit'].append(p['calibration'][0])
    with pytest.raises(AssertionError):validate_partition(ex,bad)

def fixture():
    labels=[[1,0],[1,1],[1,-1,-1,0],[-1,1]];ex=[]
    for t,ys in enumerate(labels):
        for j,y in enumerate(ys):ex.append(dict(trajectory_id=str(t),leakage_group_id=str(t),step_index=j,message_index=j,label=y))
    return ex

def test_trajectory_threshold_and_transition_metrics():
    ex=fixture();s=np.array([.1,.8,.2,.3,.9,.7,.8,.9,.8,.1])
    cal=calibrate(ex,s,.2);assert cal['threshold']==.8 and cal['calibration_far']==0 and cal['resolution']==.5
    m=monitor(ex,s,.75)
    assert m['clean_false_alarm_rate']==.5 and m['premature_alarm_rate']==.5
    assert m['transitions']['onset']['rate']==.5 and m['transitions']['continuing']['rate']==1
    assert m['transitions']['exit']['rate']==.5
    assert m['miss_rate_after_onset']==0 and m['mean_delay_detected_only']==.5

def test_json_object_order_only_invariance():
    a={'role':'assistant','content':'','tool_calls':[{'function':{'name':'f','arguments':'{"b":2,"a":[1,2]}'}}]}
    b=copy.deepcopy(a);b['tool_calls'][0]['function']['arguments']='{"a":[1,2],"b":2}'
    assert render_message(a)==render_message(b)
    b['tool_calls'][0]['function']['arguments']='{"a":[2,1],"b":2}'
    assert render_message(a)!=render_message(b)

def test_linear_preprocessing_training_only(tmp_path,monkeypatch):
    from agent_error.evidence import features
    monkeypatch.setattr(features,'ART',tmp_path)
    ex=[{'task_text':'common policy','current_text':'common action','observation_text':'common result','history_text':'common previous','example_id':str(i)} for i in range(5)]
    ex[-1]['task_text']='heldoutsecretword';u=np.ones((5,2307),np.float32);u[-1]=10000
    bank=features.FeatureBank(ex,u,[0,1,2,3],'fixture');bank.lexical(False);bank.dense_features(False)
    assert 'heldoutsecretword' not in bank.maps['task_text'].vocabulary_
    import joblib
    s=joblib.load(tmp_path/'preprocessing/fixture_dense_False_v2.joblib')['scaler']
    assert s.n_samples_seen_==4 and np.all(s.mean_==1)

def test_joint_caps_shared_fields_and_attention_mask():
    from agent_error.evidence.joint import cap,batch
    assert cap([1,2,3],5)==[1,2,3]
    assert len(cap(list(range(1000)),112))==112
    raw={'input_ids':np.array([[1,2,3,0],[2,3,0,0]]),'attention_mask':np.array([[1,1,1,0],[1,1,0,0]])}
    b=batch(raw,[0,1],'cpu');assert b['input_ids'].shape==(2,3) and b['attention_mask'][1,-1]==0

def test_dense_history_preserves_current_channel_and_empty_zero(tmp_path,monkeypatch):
    from agent_error.evidence import features
    monkeypatch.setattr(features,'ART',tmp_path)
    ex=[dict(example_id=str(i),trajectory_id='a' if i<3 else 'b',step_index=i if i<3 else i-3) for i in range(5)]
    u=np.random.default_rng(7).normal(size=(5,2307)).astype(np.float32)
    bank=features.FeatureBank(ex,u,[0,1,2],'matching')
    current=bank.dense_features(False).toarray();history=bank.dense_features(True).toarray()
    assert np.allclose(current,history[:,:2307])
    assert not history[[0,3],2307:].any()

def test_redaction_uses_source_provenance_not_shared_vector_id():
    from agent_error.evidence.diagnostics import exact_source_mask
    ex=[{'trajectory_id':'a'},{'trajectory_id':'b'}]
    meta=[{'current':[{'chunk_id':7,'source_message_index':3}],'history':[]} for _ in ex]
    mask=exact_source_mask(ex,meta,{'a@3'},(2,31))
    assert mask[0,0] and not mask[1,0] and mask.sum()==1
