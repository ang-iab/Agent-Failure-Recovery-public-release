"""Strict prediction/partition/calibration joins for authorized saved runs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.evaluation import evaluate
from agent_error.io import sha256

IDENTITY = ['example_id','trajectory_id','leakage_group_id','domain','step_index','message_index','label']
PROBABILITIES = ['prob_-1','prob_0','prob_1']

def validate_frame(frame: pd.DataFrame, examples: list[dict]) -> None:
    assert len(frame) == len(examples) and not frame.example_id.duplicated().any()
    for field in IDENTITY:
        assert frame[field].tolist() == [e[field] for e in examples], ('prediction identity mismatch',field)
    p = frame[PROBABILITIES].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(1),1,atol=1e-5)
    assert np.array_equal(p.argmax(1)-1,frame.prediction.to_numpy())

def load_previous(path: Path, examples: list[dict], parts: dict, partition='evaluation'):
    run = json.loads((path/'complete.json').read_text())
    assert not run['original_test_used'] and partition in parts
    assert sha256(Path(run['checkpoint'])) == run['checkpoint_sha256']
    frame = pd.read_csv(path/f'{partition}_predictions.csv',float_precision='round_trip')
    ex = [examples[i] for i in parts[partition]]
    validate_frame(frame,ex)
    calibration = json.loads((path/'calibration.json').read_text())
    assert calibration['example_ids'] == [examples[i]['example_id'] for i in parts['calibration']]
    assert set(calibration['group_ids']) == {examples[i]['leakage_group_id'] for i in parts['calibration']}
    assert not set(calibration['group_ids']) & {e['leakage_group_id'] for e in ex}
    metrics = json.loads((path/'metrics.json').read_text())[partition]
    assert evaluate(ex,frame.prediction.to_numpy()) == metrics['classification']['all']
    for target in [.1,.2]:
        selected = [r for r in calibration['operating_points'] if r['target']==target]
        assert len(selected)==1
        saved = [r['calibration'] for r in metrics['alarm_operating_points'] if r['calibration']['target']==target]
        assert saved == selected
        frame[f'threshold_{target:g}'] = selected[0]['threshold']
        margin = frame['prob_-1']-selected[0]['threshold']
        assert np.array_equal(frame['prob_-1']>selected[0]['threshold'],margin>0)
    frame['plan'] = run['plan']; frame['seed'] = run['config']['seed']; frame['model'] = run['config']['name']
    return frame, ex, run, metrics, calibration
