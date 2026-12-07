import copy
import numpy as np
import pytest
from agent_error.monitoring.selection import threshold,choose,summarize_candidate
from agent_error.monitoring.calibration import repeat_components,group_indices,stability
from agent_error.episodes.metrics import episode_metrics

def fixture(ys,group='g',tid='t'):
 return [dict(example_id=f'{tid}:{i}',trajectory_id=tid,leakage_group_id=group,label=y,step_index=i,message_index=2*i+3,domain='fixture') for i,y in enumerate(ys)]

def test_horizon_and_ties():
 e=fixture([1,-1,-1,1,-1,1,-1]);s=np.array([0,.4,.6,0,.5,0,.8])
 m=episode_metrics(e,s,.5)
 assert m['counts']['episodes']==3 and m['counts']['episodes_detected_within_1']==2
 assert m['counts']['onset_flags']==1 and m['counts']['missed_episodes']==1
 clean=fixture([1,1],'c','c');cal=threshold(clean,np.array([.1,.9]),.1)
 assert cal['threshold']==.9 and cal['calibration_far']==0 and cal['clean_maximum_ties']==1

def test_shared_candidates_and_tiebreak():
 c=[dict(candidate_id=str(i),checkpoint_sha256=str(i),selection_probability_sha256=str(i),selection_ids_hash='s',epoch=i,learning_rate=.001,macro_f1=f,timely=t) for i,f,t in [(1,.5,.1),(2,.6,.0),(3,.5,.2)]]
 result=choose(c);assert result['F']==c[1] and result['M']==c[2]
 c[0]['timely']=None;c[1]['timely']=None;c[2]['timely']=None
 r=choose(c);assert r['monitoring_fallback'] and r['same_checkpoint']
 c[2]['selection_ids_hash']='different'
 with pytest.raises(AssertionError):choose(c)

def test_empty_clean_and_episodes():
 e=fixture([1,1]);p=np.array([[.1,.1,.8],[.2,.1,.7]])
 assert summarize_candidate(e,p)['timely'] is None
 assert threshold(fixture([-1]),np.array([.5]),.1)['threshold'] is None

def test_integer_monotonic_limits():
 e=sum([fixture([1],str(i),str(i)) for i in range(11)],[]);s=np.linspace(0,1,11)
 a=threshold(e,s,.1);b=threshold(e,s,.2)
 assert a['allowed_false_alarms']==1 and b['allowed_false_alarms']==2
 assert np.all((s>a['threshold']) <= (s>b['threshold']))

def test_whole_group_multiplicity_loco_denominators():
 e=fixture([1,1],'a','a')+fixture([-1,1],'a','b')+fixture([1],'b','c')
 s=np.array([.1,.2,.9,.7,.8]);g=group_indices(e)
 ex,sc=repeat_components(e,s,g,['a','a','b'])
 assert len(ex)==9 and len({x['trajectory_id'] for x in ex})==5
 r=stability(e,s,.1,replicates=12)
 for row in r['loco']:assert row['held_component'] not in row['calibration_components']
 assert r['loco_counts']['clean_trajectories']==2 and r['loco_counts']['episodes']==1
 assert len(r['bootstrap'])==12

def test_no_c_e_before_freeze(tmp_path,monkeypatch):
 from agent_error.monitoring import common
 monkeypatch.setattr(common,'OUT',tmp_path)
 d=common.ScopedData.__new__(common.ScopedData)
 with pytest.raises(PermissionError):d.load('outer1','calibration')
 with pytest.raises(PermissionError):d.load('outer1','evaluation')

def test_fixed_horizon_has_no_score_truncation():
 import inspect
 from agent_error.monitoring.banks import run_bank
 source=inspect.getsource(run_bank)
 assert "range(1,cfg['max_epochs']+1)" in source and 'break' not in source and 'patience' not in source

def test_group_bootstrap_seed_pooling():
 from agent_error.monitoring.analysis import bootstrap,values,RATES
 # Two groups, two separately fitted seeds. Confusion matrices and counts,
 # not probabilities, are summed within a component bootstrap draw.
 left=np.ones((2,2,9+2*len(RATES)));right=left.copy()
 right[:,:,0]+=2
 out=bootstrap(left,right,['a','b'],replicates=10,seed=4)
 expected=(values(right.sum(0))-values(left.sum(0))).mean(0)[0]
 assert out['metrics']['macro_f1']['difference']==expected
 zero=bootstrap(left,left,['a','b'],replicates=10)
 assert all(m['difference']==0 and m['ci95']==[0,0] for m in zero['metrics'].values())

def test_undefined_loco_never_borrows_and_preserves_counts():
 e=fixture([1],'a','a')+fixture([-1],'b','b');s=np.array([.2,.8])
 r=stability(e,s,.1,replicates=30)
 assert r['undefined_held_components']==1
 assert r['loco_counts']['episodes']==1 and r['loco_counts']['clean_trajectories']==0
 assert r['loco_rates']['clean_trajectory_far'] is None and r['undefined_bootstrap_draws']>0

def test_original_test_guard_and_v2_disconnected():
 from agent_error.evidence.guard import forbidden_path
 assert forbidden_path('data/processed/test.jsonl')
 assert forbidden_path('artifacts/representations/x/test.npz')
 import inspect
 from agent_error.monitoring import banks,evaluate
 assert 'relations_v2' not in inspect.getsource(banks) and 'relations_v2' not in inspect.getsource(evaluate)

def test_float32_probability_csv_preserves_exact_threshold_tie(tmp_path):
 import pandas as pd
 # Float32 shortest decimal is insufficient when later parsed as float64:
 # 0.9999999 > float(float32(0.9999999)) would create a spurious strict flag.
 p=np.array([.9999999,.13762498],dtype=np.float32)
 f=pd.DataFrame({'score':p.astype(np.float64),'threshold':p.astype(np.float64)})
 path=tmp_path/'scores.csv';f.to_csv(path,index=False)
 back=pd.read_csv(path,float_precision='round_trip')
 assert np.array_equal(back.score.to_numpy(),p.astype(float))
 assert not (back.score>back.threshold).any()
