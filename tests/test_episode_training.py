import inspect
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from agent_error.episodes.models import ExtendedDetector, transition_targets, balanced_weights, objective_loss
from agent_error.episodes.training import fit_scaler, Inputs, predict
from agent_error.history_neural import ForwardGRU, seed_everything
from agent_error.evidence.models import EvidenceModel

def cfg(family='E3', **changes):
    return dict(family=family, hidden=8, dropout=0., batch_trajectories=2, **changes)

def example(labels, tid='a'):
    return [dict(trajectory_id=tid, step_index=i, label=y, leakage_group_id=tid) for i,y in enumerate(labels)]

def memory(n=3):
    return [torch.randn(n,1536),torch.randn(n,31,768),torch.zeros(n,31,dtype=torch.long),
            torch.ones(n,31,dtype=torch.bool),torch.zeros(n,31),torch.zeros(n,31),torch.ones(n,3)]

def test_boundary_targets_and_absent_weights():
    ex=example([-1,-1,0,1,-1,1])+example([1,0],'b')
    assert transition_targets(ex).tolist()==[0,1,2,3,0,2,3,3]
    w,c=balanced_weights(torch.tensor([0,0,3,-100]),4)
    assert c.tolist()==[2,0,0,1] and w.tolist()==[.75,0,0,1.5]

def test_loss_zero_weights_padding_and_normalization():
    torch.manual_seed(4); z=torch.randn(2,4,3,requires_grad=True); t=torch.tensor([[0,1,2,-100],[3,-100,-100,-100]])
    y=torch.tensor([[0,0,1,-100],[2,-100,-100,-100]]); w=torch.tensor([2.,3.,4.]); valid=y!=-100
    loss,_=objective_loss(z,y,t,w)
    torch.testing.assert_close(loss,F.cross_entropy(z[valid],y[valid],weight=w))
    weighted,_=objective_loss(z,y,t,w,boundary_beta=2)
    ww=w[y[valid]]*(1+2*((t[valid]==0)|(t[valid]==2)))
    expected=(F.cross_entropy(z[valid],y[valid],reduction='none')*ww).sum()/ww.sum()
    torch.testing.assert_close(weighted,expected)
    changed=z.detach().clone();changed[~valid]=1e8
    torch.testing.assert_close(objective_loss(changed,y,t,w,boundary_beta=2)[0],weighted)
    weighted.backward();assert (z.grad[~valid]==0).all()

@pytest.mark.parametrize('family',['E3','Wg'])
def test_zero_auxiliary_preserves_initialization_predictions_and_rng(family):
    seed_everything(467)
    base=ForwardGRU(12,8,0.) if family=='E3' else EvidenceModel('Wg',8,0.)
    baseline_rng=torch.get_rng_state()
    seed_everything(467);model=ExtendedDetector(cfg(family,objective='T1'),12)
    assert torch.equal(baseline_rng,torch.get_rng_state())
    for k,v in base.state_dict().items():torch.testing.assert_close(v,model.base.state_dict()[k],rtol=0,atol=0)
    inputs=[torch.randn(3,4,12),torch.tensor([4,2,3])] if family=='E3' else memory()
    actual=model(*inputs)[0];expected=base(*inputs);expected=expected[0] if family=='Wg' else expected
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)

def test_auxiliary_and_feature_gradients_and_no_label_inputs():
    m=ExtendedDetector(cfg(features='relations',objective='T1'),12)
    z,t,_=m(torch.randn(2,3,12),torch.tensor([3,2]),features=torch.randn(2,3,32))
    y=torch.tensor([[0,0,2],[1,0,-100]]);targets=torch.tensor([[0,1,2],[3,0,-100]])
    loss,_=objective_loss(z,y,targets,torch.ones(3),aux_logits=t,transition_weights=torch.ones(4),auxiliary_weight=.3)
    loss.backward()
    for name in ['base.gru.weight_hh_l0','base.gru.weight_ih_l0','transition_head.weight','feature_projection.0.weight','feature_correction.0.weight']:
        assert dict(m.named_parameters())[name].grad.norm()>0
    assert list(inspect.signature(m.forward).parameters)==['inputs','features']
    assert not any('encoder' in n for n,_ in m.named_parameters())

def test_gru_prefix_padding_and_reset():
    m=ExtendedDetector(cfg(features='relations',objective='T1'),12).eval()
    x=torch.randn(2,5,12);f=torch.randn(2,5,32)
    z=m(x,torch.tensor([5,3]),features=f)[0]
    short=m(x[:1,:3],torch.tensor([3]),features=f[:1,:3])[0]
    torch.testing.assert_close(z[:1,:3],short,rtol=1e-5,atol=1e-6)
    x[1,3:]=999;f[1,3:]=-999
    changed=m(x,torch.tensor([5,3]),features=f)[0]
    torch.testing.assert_close(z[1,:3],changed[1,:3],rtol=0,atol=0)
    alone=m(x[1:2,:3],torch.tensor([3]),features=f[1:2,:3])[0]
    torch.testing.assert_close(z[1,:3],alone[0],rtol=1e-5,atol=1e-6)

def test_wg_empty_history_cannot_affect_feature_branch():
    m=ExtendedDetector(cfg('Wg',features='relations',objective='T1')).eval();inputs=memory()
    inputs[3][:,24:]=False;f=torch.randn(3,32)
    z,t,a=m(*inputs,features=f);inputs[1][:,24:]=1e8
    zz,tt,b=m(*inputs,features=f)
    torch.testing.assert_close(z,zz);torch.testing.assert_close(t,tt);assert (a['gate']==0).all()

def test_scaling_and_inference_do_not_read_labels():
    values=np.array([[0.,2.],[2.,4.],[1000.,2000.]])
    s=fit_scaler(values,[0,1]);np.testing.assert_equal(s.mean_,[1,3])
    ex=example([1,0,-1]);x=np.random.default_rng(4).normal(size=(3,12))
    config=cfg();scaler=fit_scaler(x,[0,1]);data=Inputs(ex,x,[0,1,2],config,'cpu',None,scaler)
    m=ExtendedDetector(config,12);p,_=predict(m,data)
    for e in ex:e.pop('label')
    other=Inputs(ex,x,[0,1,2],config,'cpu',None,scaler)
    np.testing.assert_array_equal(p,predict(m,other)[0])

def test_nonrelational_and_relation_capacity_match():
    a=ExtendedDetector(cfg('Wg',features='relations'));b=ExtendedDetector(cfg('Wg',features='nonrelational'))
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())

def test_zero_auxiliary_one_optimizer_step_equals_base():
    seed_everything(9);base=ForwardGRU(12,8,0.)
    seed_everything(9);model=ExtendedDetector(cfg(objective='T1'),12)
    x=torch.randn(2,3,12);lengths=torch.tensor([3,2]);y=torch.tensor([[0,1,2],[1,0,-100]])
    t=torch.tensor([[0,2,3],[3,0,-100]]);valid=y!=-100;weights=torch.tensor([1.,2.,3.])
    a=torch.optim.AdamW(base.parameters(),lr=.001);b=torch.optim.AdamW(model.parameters(),lr=.001)
    a.zero_grad();b.zero_grad()
    F.cross_entropy(base(x,lengths)[valid],y[valid],weight=weights).backward()
    z,tz,_=model(x,lengths);objective_loss(z,y,t,weights,aux_logits=tz,transition_weights=torch.ones(4),auxiliary_weight=0.,boundary_beta=0.)[0].backward()
    a.step();b.step()
    for name,value in base.state_dict().items():torch.testing.assert_close(value,model.base.state_dict()[name],rtol=1e-5,atol=1e-7)
    assert model.transition_head.weight.grad is None

def test_new_run_entry_point_rejects_original_test_before_access():
    from agent_error.episodes.runs import Experiment
    exp=Experiment.__new__(Experiment)
    for plan in ['test','transfer_tau2','original_test']:
        with pytest.raises(AssertionError,match='authorized'):exp.candidate({},plan)
