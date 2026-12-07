import numpy as np
import pandas as pd
import pytest
from agent_error.episodes.uncertainty import seed_summary,group_statistics,metrics_from_statistics,paired_interval
from agent_error.evaluation import evaluate
from agent_error.episodes.metrics import episode_metrics

def fixture():
    ex=[]
    for g,ys in [('a',[-1,1]),('a',[1,1]),('b',[0,-1,-1]),('b',[1])]:
        tid=str(len(ex))
        for j,y in enumerate(ys):ex.append(dict(example_id=f'{tid}:{j}',trajectory_id=tid,step_index=j,message_index=10*j+2,label=y,leakage_group_id=g))
    pred=[-1,-1,1,1,0,1,-1,1]
    frame=pd.DataFrame({'example_id':[e['example_id'] for e in ex],'prediction':pred,'prob_-1':[.8,.6,.1,.1,.2,.1,.7,.1],'threshold_0.1':.5})
    return ex,frame

def test_pool_statistics_match_direct_and_keep_components():
    ex,frame=fixture();groups,stats=group_statistics(ex,[frame],.1)
    assert groups==['a','b'] and stats.shape[0]==2
    assert stats[:,0,:9].sum(axis=1).tolist()==[4,4]
    result=metrics_from_statistics(stats.sum(0))[0]
    assert result[0]==pytest.approx(evaluate(ex,frame.prediction)['macro_f1'])
    assert result[1]==pytest.approx(episode_metrics(ex,frame['prob_-1'],.5)['rates']['episode_detection_rate'])
    # Resampling component a twice duplicates BOTH of its trajectories, all four steps.
    assert stats[[0,0],0,:9].sum()==8

def test_seed_summary_sample_sd_and_no_probability_ensemble():
    df=pd.DataFrame({'model':['m']*3,'seed':[467,468,469],'f1':[.2,.4,.6]})
    r=seed_summary(df,['model'],['f1']).iloc[0]
    assert r.f1_mean==pytest.approx(.4) and r.f1_sd==pytest.approx(.2)
    with pytest.raises(AssertionError):seed_summary(pd.concat([df,df.iloc[:1]]),['model'],['f1'])

def test_paired_bootstrap_averages_seed_differences_inside_draw():
    ex,frame=fixture();other=frame.copy();other['prediction']=[e['label'] for e in ex]
    groups,a=group_statistics(ex,[frame,other],.1);_,b=group_statistics(ex,[other,frame],.1)
    out=paired_interval(groups,a,b,replicates=51)
    assert out['metrics']['macro_f1']['difference']==pytest.approx(0)
    assert out['metrics']['macro_f1']['ci95_percentile']==pytest.approx([0,0])
    assert out['actual_trained_seeds_left_right']==[2,2]
    same=paired_interval(groups,a[:,:1],a[:,:1],replicates=10)
    assert all(m['difference']==pytest.approx(0) for m in same['metrics'].values() if np.isfinite(m['difference']))
