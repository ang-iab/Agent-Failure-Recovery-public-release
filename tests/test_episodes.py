import numpy as np
import pytest
from agent_error.episodes.metrics import intervals, episode_metrics, compare_legacy

def examples(labels, trajectory='t', group='g'):
    # Raw message gaps and missing observations must not affect ordinal delays.
    return [dict(example_id=f'{trajectory}:{i}',trajectory_id=trajectory,leakage_group_id=group,
                 step_index=i,message_index=2+7*i,label=y,observation_text='') for i,y in enumerate(labels)]

def calculate(labels, alarms):
    return compare_legacy(examples(labels),np.array(alarms,float),.5)

def test_stale_only_legacy_hit_is_not_episode_hit():
    old,new=calculate([1,-1,-1,1,1],[0,0,0,0,1])
    assert old['n_misses']==0
    assert new['counts']['legacy_nonincorrect_only_hits']==1
    assert new['rates']['strict_erroneous_trajectory_detection']==0
    assert new['rates']['episode_detection_rate']==0
    assert new['counts']['after_flagged_steps']==1
    assert new['detected_only_delay']['mean'] is None

def test_second_episode_cannot_rescue_first():
    old,new=calculate([1,-1,1,-1,-1,1],[0,0,0,1,0,0])
    assert new['rates']['episode_detection_rate']==.5
    assert new['rates']['first_episode_detection_rate']==0
    assert new['rates']['strict_erroneous_trajectory_detection']==1
    assert new['counts']['episodes']==2
    assert new['rates']['episode_detection_within_3']==.5

@pytest.mark.parametrize('labels,alarms',[
    ([1,0,1],[0,0,0]),([1,0],[1,0]),([1,-1,-1],[1,0,0]),
    ([-1],[0]),([-1],[1]),([-1,-1,-1],[1,1,1]),([1,-1,0],[1,1,1])])
def test_empty_clean_terminal_repeated_and_premature(labels,alarms):
    old,new=calculate(labels,alarms)
    c=new['counts']
    assert c['detected_episodes']+c['missed_episodes']==c['episodes']
    assert c['first_episodes_detected']<=c['strict_detected_error_trajectories']<=c['legacy_detected_error_trajectories']
    assert len(new['detected_only_delay']['values'])==c['detected_episodes']

def test_episode_end_bounds_horizons_and_ordinal_delay():
    _,n=calculate([-1,1,-1,-1,-1,-1,1],[0,1,0,0,1,0,1])
    assert intervals([-1,1,-1,-1,-1,-1,1])==[(0,0),(2,5)]
    assert n['detected_only_delay']['values']==[2]
    assert n['rates']['episode_detection_within_1']==0
    assert n['rates']['episode_detection_within_3']==.5
    assert n['counts']['exit_false_flags']==2

def test_active_flag_at_onset_not_suppressed():
    _,n=calculate([1,-1,-1,1],[1,1,1,1])
    assert n['rates']['episode_onset_recall']==1
    assert n['rates']['premature_alarm_trajectory_rate']==1
    assert n['rates']['alarm_first_error_exact_errors']==0

def test_strict_ties_and_per_fold_margins():
    ex=examples([-1,1],'a','a')+examples([-1,1],'b','b')
    scores=np.array([.6,.7,.6,.7]); thresholds=np.array([.6,.6,.5,.5])
    a=episode_metrics(ex,scores,thresholds);b=episode_metrics(ex,scores-thresholds,0.)
    assert a['counts']==b['counts'] and a['rates']==b['rates']
    assert a['rates']['episode_detection_rate']==.5
    with pytest.raises(AssertionError):episode_metrics(ex,scores,[.6,.5,.5,.5])

def test_prediction_join_rejects_label_or_identity_mismatch():
    import pandas as pd
    from agent_error.episodes.predictions import validate_frame
    ex=examples([-1,1]);ex=[dict(e,domain='d') for e in ex]
    frame=pd.DataFrame(ex);frame['prediction']=[-1,1]
    frame['prob_-1']=[.8,.1];frame['prob_0']=[.1,.1];frame['prob_1']=[.1,.8]
    validate_frame(frame,ex)
    broken=frame.copy();broken.loc[0,'label']=1
    with pytest.raises(AssertionError):validate_frame(broken,ex)
    with pytest.raises(AssertionError):validate_frame(frame.iloc[::-1],ex)

def test_matched_history_graph_initialization_and_capacity():
    import torch
    from agent_error.evidence.models import EvidenceModel
    torch.manual_seed(467);wh=EvidenceModel('Wh')
    torch.manual_seed(467);wg=EvidenceModel('Wg')
    for key,value in wh.state_dict().items():assert torch.equal(value,wg.state_dict()[key])
    assert sum(p.numel() for p in wg.parameters())-sum(p.numel() for p in wh.parameters())==193
