import numpy as np
import pytest

from agent_error.evaluation import evaluate, paired_group_bootstrap


def example(traj, index, label):
    return {"trajectory_id": traj, "message_index": index, "label": label, "leakage_group_id": traj}


def test_hand_computed_metrics_and_no_error_convention():
    rows = [example("error", 2, 1), example("error", 7, -1),
            example("clean", 3, 0), example("clean", 5, 1)]
    score = evaluate(rows, [1, -1, -1, 1])
    assert score["accuracy"] == .75
    assert score["macro_f1"] == pytest.approx((2 / 3 + 0 + 1) / 3)
    assert score["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 2]]
    assert score["first_error_accuracy_all"] == .5
    assert score["first_error_accuracy_errors_only"] == 1
    assert score["clean_trajectory_false_alarm_rate"] == 1
    assert score["n_clean_trajectories"] == 1


def test_first_error_uses_message_order_and_missing_prediction_is_wrong():
    rows = [example("error", 9, -1), example("error", 4, -1), example("clean", 2, 1)]
    score = evaluate(rows, [-1, 1, 1])
    assert score["first_error_accuracy_all"] == .5
    assert score["first_error_accuracy_errors_only"] == 0
    assert score["clean_trajectory_false_alarm_rate"] == 0
    score = evaluate(rows, [1, 1, 1])
    assert score["first_error_accuracy_errors_only"] == 0


def test_zero_denominators_are_null_and_macro_always_three_classes():
    clean = evaluate([example("x", 1, 1)], [1])
    assert clean["first_error_accuracy_errors_only"] is None
    assert clean["macro_f1"] == pytest.approx(1 / 3)
    error = evaluate([example("x", 1, -1)], [-1])
    assert error["clean_trajectory_false_alarm_rate"] is None


def test_bootstrap_identical_predictions_have_zero_difference():
    rows = [example(str(i), 2, [-1, 0, 1][i % 3]) for i in range(9)]
    predictions = np.array([e["label"] for e in rows])
    result = paired_group_bootstrap(rows, predictions, predictions, 467, 100)
    assert result["difference"] == 0
    assert result["ci95_percentile"] == [0, 0]
