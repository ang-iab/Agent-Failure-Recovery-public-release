"""One isolated deterministic retraining check; never evaluates an outer/test fold."""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from agent_error.io import write_json,sha256
from .common import OUT,ART,event

def main():
    rid='screen__Wg_T1w0.1_lr0.001_s467';source=OUT/'runs'/rid
    destination=OUT/'reproduction';artifacts=ART/'reproduction';destination.mkdir(exist_ok=True)
    for name in ['metric_version_manifest.json','partitions.json','partition_manifest.csv','partition_summary.json']:
        if (destination/name).exists():assert sha256(destination/name)==sha256(OUT/name)
        else:shutil.copyfile(OUT/name,destination/name)
    env=dict(os.environ,AFR_EPISODE_RESULTS=str(destination),AFR_EPISODE_ARTIFACTS=str(artifacts))
    subprocess.run([sys.executable,'-m','agent_error.episodes.run_one','--config',str(source/'config.json'),'--plan','screen','--device','cuda'],env=env,check=True)
    original=json.loads((source/'complete.json').read_text());repeat=json.loads((destination/'runs'/rid/'complete.json').read_text())
    assert original['config']==repeat['config'] and not repeat['outer_evaluated']
    a=torch.load(original['checkpoint'],map_location='cpu',weights_only=False)
    b=torch.load(repeat['checkpoint'],map_location='cpu',weights_only=False)
    equal=all(torch.equal(a['state'][k],b['state'][k]) for k in a['state'])
    comparisons={}
    for part in ['selection','calibration']:
        left=pd.read_csv(source/f'{part}_predictions.csv',float_precision='round_trip')
        right=pd.read_csv(destination/'runs'/rid/f'{part}_predictions.csv',float_precision='round_trip')
        assert left.example_id.tolist()==right.example_id.tolist()
        cols=['prob_-1','prob_0','prob_1'];delta=float(np.abs(left[cols].to_numpy()-right[cols].to_numpy()).max())
        comparisons[part]={'max_probability_difference':delta,'identical_argmax':bool(np.array_equal(left.prediction,right.prediction))}
        assert delta==0 and comparisons[part]['identical_argmax']
    assert equal and original['training']['best_epoch']==repeat['training']['best_epoch']
    result={'run':rid,'reproduction_run':str(destination/'runs'/rid),'state_tensors_bitwise_identical':equal,
        'selected_epoch':repeat['training']['best_epoch'],'comparisons':comparisons,'extra_outer_evaluations':0,'original_test_used':False,
        'count_as_independent_training_seed':False,'training_seconds':repeat['stage_training_seconds']}
    write_json(OUT/'reproducibility_check.json',result);event('deterministic_retraining','verified',**result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
