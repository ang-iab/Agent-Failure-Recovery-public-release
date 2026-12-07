import numpy as np
import pytest
import torch

from agent_error.history_neural import (ForwardGRU, PreparedInputs, masked_loss, pooled_features,
                                        predict_prepared, step_windows, train_neural, predict_checkpoint)
from agent_error.history_analysis import grouped_folds, group_bootstrap, transitions
from agent_error.history_linear import fit_channels, channel_features


def examples(labels=(1, -1, -1, 0, 1)):
    return [dict(label=y, trajectory_id="a", task_id="task", leakage_group_id="group",
                 step_index=i, message_index=2*i, split="train") for i, y in enumerate(labels)]


def test_pooled_history_and_windows_exclude_current_future_and_old():
    ex = examples()
    u = np.arange(10, dtype=np.float32).reshape(5, 2)
    assert step_windows(ex, 1) == [[0], [0, 1], [1, 2], [2, 3], [3, 4]]
    result = pooled_features(u, ex, 1)
    np.testing.assert_array_equal(result[:, :2], u)
    np.testing.assert_array_equal(result[1:, 2:4], u[:-1])
    np.testing.assert_array_equal(result[:, -1], [1, 0, 0, 0, 0])
    assert not pooled_features(u, ex, 0)[:, 2:4].any()
    np.testing.assert_array_equal(pooled_features(u, ex, None)[4, 2:4], u[:4].mean(0))


def test_gru_shapes_padding_order_reset_and_future_invariance():
    torch.manual_seed(2)
    model = ForwardGRU(6, 8, .2).eval()
    u = torch.randn(3, 7, 6)
    lengths = torch.tensor([2, 7, 4])  # deliberately unsorted
    logits = model(u, lengths)
    assert logits.shape == (3, 7, 3)
    for i, length in enumerate(lengths):
        alone = model(u[i:i+1, :length], length.reshape(1))
        torch.testing.assert_close(logits[i, :length], alone[0])
    changed = u.clone(); changed[0, 2:] = 1000; changed[2, 4:] = -1000
    changed_logits = model(changed, lengths)
    for i, length in enumerate(lengths):
        torch.testing.assert_close(logits[i, :length], changed_logits[i, :length])
    prefix = model(u[1:2, :3], torch.tensor([3]))
    torch.testing.assert_close(prefix[0], logits[1, :3])
    # A repeated call has no hidden state left from a different trajectory.
    model(u, lengths)
    torch.testing.assert_close(prefix, model(u[1:2, :3], torch.tensor([3])))


def test_masked_loss_and_recurrent_gradients():
    model = ForwardGRU(4, 5, 0)
    u = torch.randn(2, 4, 4)
    y = torch.tensor([[0, 1, -100, -100], [2, 0, 1, 2]])
    logits = model(u, torch.tensor([2, 4]))
    weights = torch.tensor([2., 3., 1.])
    loss = masked_loss(logits, y, weights)
    flat = torch.nn.functional.cross_entropy(logits[y != -100], y[y != -100], weight=weights)
    torch.testing.assert_close(loss, flat)
    changed = logits.detach().clone(); changed[y == -100] = 999
    torch.testing.assert_close(loss, masked_loss(changed, y, weights))
    loss.backward()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in model.parameters())


def test_restricted_gru_really_discards_older_inputs_and_counts_steps():
    cfg = dict(family="E3", window=1, batch_steps=3, batch_trajectories=2)
    ex = examples()
    rng = np.random.default_rng(0)
    u = rng.normal(size=(5, 4)).astype(np.float32)
    model = ForwardGRU(4, 5, 0).eval()
    pred = predict_prepared(model, PreparedInputs(u, ex, cfg, "cpu"))
    changed = u.copy(); changed[0] += 999
    after = predict_prepared(model, PreparedInputs(changed, ex, cfg, "cpu"))
    np.testing.assert_allclose(pred[2:], after[2:], atol=1e-6)
    assert not np.allclose(pred[0], after[0])
    changed_labels = [dict(e, label=-e["label"]) for e in ex]
    np.testing.assert_allclose(pred, predict_prepared(model, PreparedInputs(u, changed_labels, cfg, "cpu")), atol=1e-6)


def test_transition_definitions_include_initial_error_and_clean():
    ex = examples((-1, -1, 0, -1, 1))
    metrics = transitions(ex, np.array([-1, 1, -1, -1, 1]))
    assert metrics["onset"]["n_steps"] == 2 and metrics["onset"]["value"] == 1
    assert metrics["continuing"]["value"] == 0
    assert metrics["exit"]["value"] == .5
    assert transitions(examples((1, 1)), np.array([1, 1]))["onset"]["value"] is None


def test_cv_preserves_complete_duplicate_components():
    ex = []
    for task in range(18):
        ex.extend([dict(e, task_id=f"task{task}", trajectory_id=f"t{task}",
                        leakage_group_id=f"duplicate{task//2}") for e in examples()])
    for train, valid in grouped_folds(ex):
        assert not {ex[i]["leakage_group_id"] for i in train} & {ex[i]["leakage_group_id"] for i in valid}


def test_task_bootstrap_identical_predictions():
    ex = examples()
    pred = np.array([1, -1, 0, 0, 1])
    result = group_bootstrap(ex, [pred], [pred, pred, pred], replicates=10)
    assert result["difference"] == 0 and result["ci95_percentile"] == [0, 0]


def test_lexical_channels_fit_only_training_and_are_shared():
    cfg = {"vectorizer": {"min_df": 1, "norm": "l2", "ngram_range": [1, 1]}}
    train = [{field: "training words" for field in ["task_text", "current_text", "observation_text", "history_text"]}]
    dev = [{field: "developmentsecret" for field in train[0]}]
    mappings = fit_channels(train, cfg)
    assert all("developmentsecret" not in v.vocabulary_ for v in mappings.values())
    current = channel_features(mappings, train, False)
    history = channel_features(mappings, train, True)
    np.testing.assert_array_equal(current.toarray(), history[:, :current.shape[1]].toarray())
    assert channel_features(mappings, dev, True).nnz == 0


def test_scaler_uses_only_training_and_checkpoint_reproduces(tmp_path):
    train = examples((-1, 0, 1, -1, 0, 1))
    dev = examples((-1, 0, 1))
    u = np.arange(24, dtype=np.float32).reshape(6, 4)
    v = np.full((3, 4), 1000, dtype=np.float32)
    cfg = dict(family="E1", hidden=8, dropout=0, window=0, seed=5,
               learning_rate=.001, weight_decay=.0001, max_epochs=1, patience=1,
               gradient_clip=1., batch_steps=4, batch_trajectories=2)
    checkpoint = tmp_path / "model.pt"
    probs, info = train_neural(u, v, train, dev, cfg, tmp_path, checkpoint, "cpu")
    saved = torch.load(checkpoint, weights_only=False)
    np.testing.assert_array_equal(saved["scaler_mean"], u.mean(0))
    assert info["scaler_fit_steps"] == 6
    np.testing.assert_allclose(predict_checkpoint(checkpoint, v, dev, "cpu"), probs, atol=1e-6)


def test_test_inputs_are_disabled_in_development_loader():
    from agent_error.history_experiment import load_data
    with pytest.raises(AssertionError, match="Test unavailable"):
        load_data("test", {"encoder": {}})
