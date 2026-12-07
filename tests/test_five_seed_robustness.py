"""Fixtures for fixed extension scope and the unchanged five-seed estimand."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent_error.five_seed_robustness.common import bank_id, matrix, verify_bank_sources
from agent_error.five_seed_robustness.analysis import aligned_stats
from agent_error.monitoring.analysis import bootstrap
from agent_error.episodes.uncertainty import seed_summary


def test_only_fixed_48_new_banks():
    cfg = json.loads(Path('configs/five_seed_robustness.json').read_text())
    jobs = matrix(cfg)
    assert len({bank_id(j) for j in jobs}) == 48
    assert {j[2] for j in jobs} == {470, 471}
    assert all(j[0] != 'screen' for j in jobs)
    wrong = copy.deepcopy(cfg); wrong['added_seeds'] = [470, 472]
    with pytest.raises(AssertionError): matrix(wrong)


def test_later_analysis_inventory_does_not_relax_training_hashes():
    base = {'src/agent_error/final_consistency/banks.py':'frozen-training'}
    extra = {'src/agent_error/final_consistency/analysis.py':'later-analysis'}
    assert verify_bank_sources(dict(base, **extra), base) == extra
    with pytest.raises(AssertionError): verify_bank_sources(dict(base, **{'unexpected.py':'x'}), base)
    with pytest.raises(AssertionError): verify_bank_sources(dict(base, **{'src/agent_error/final_consistency/banks.py':'changed'}), base)


def frames():
    f = pd.DataFrame([dict(example_id=f'{g}:{i}', trajectory_id=f'{g}:{i}', leakage_group_id=g,
                           domain='fixture', step_index=0, message_index=4, label=y, prediction=y,
                           **{'prob_-1':.8 if y == -1 else .1,'prob_0':.1,'prob_1':.1 if y == -1 else .8,
                              'threshold_0.1':.5}) for g in ['a','b'] for i,y in enumerate([-1,1])])
    return {(name,seed):f.copy() for name in ['left','right'] for seed in range(5)}


def test_alignment_and_component_axis_not_seed_pseudoreplication():
    f = frames(); groups, stats = aligned_stats(f, ['left','right'], list(range(5)), .1)
    assert groups == ['a','b'] and stats['left'].shape == (2,5,21)
    out = bootstrap(stats['left'], stats['right'], groups, replicates=11, seed=947)
    assert out['groups'] == 2 and out['seeds'] == 5
    assert out['metrics']['macro_f1']['difference'] == 0
    f['right',4].loc[0,'example_id'] = 'wrong'
    with pytest.raises(AssertionError):aligned_stats(f, ['left','right'], list(range(5)), .1)


def test_shared_component_draws_and_seed_average_inside_draw():
    groups, stats = aligned_stats(frames(), ['left','right'], list(range(5)), .1)
    a = stats['left'].copy(); b = a.copy()
    # Exchange two seed-specific predictions. Every component draw cancels them.
    a[:,0,:9] = 0; a[:,0,2] = 1; a[:,0,8] = 1
    b[:,1,:9] = a[:,0,:9]; b[:,0,:9] = stats['left'][:,0,:9]
    out = bootstrap(a,b,groups,replicates=29,seed=947)
    assert out['metrics']['macro_f1']['difference'] == pytest.approx(0)
    assert out['metrics']['macro_f1']['ci95'] == pytest.approx([0,0])
    rng=np.random.default_rng(947)
    per_draw=np.array([rng.integers(2,size=2) for _ in range(29)])
    assert np.array_equal(per_draw,np.random.default_rng(947).integers(2,size=(29,2)))
    assert a[[0,0],:,:9].sum(0).sum() == 20 # all trajectories of the duplicated component, five separate seeds


def test_sample_sd_of_five_metrics_not_probability_ensemble():
    f=pd.DataFrame({'family':['m']*5,'seed':[467,468,469,470,471],'metric':[.1,.2,.3,.4,.5]})
    r=seed_summary(f,['family'],['metric']).iloc[0]
    assert r.n_seeds == 5 and r.metric_mean == pytest.approx(.3)
    assert r.metric_sd == pytest.approx(np.std([.1,.2,.3,.4,.5],ddof=1))
