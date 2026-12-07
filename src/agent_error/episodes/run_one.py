"""Train/reuse one saved candidate; no outer-evaluation or original-test option."""
import argparse
import json
from pathlib import Path
from .runs import Experiment

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--plan',choices=['screen','outer1','outer2','outer3'],required=True)
    parser.add_argument('--device',default='cuda')
    a=parser.parse_args()
    run=Experiment(a.device).candidate(json.loads(a.config.read_text()),a.plan)
    print(json.dumps({k:run[k] for k in ['run_id','selection_macro_f1','training_reused','checkpoint']},indent=2))
