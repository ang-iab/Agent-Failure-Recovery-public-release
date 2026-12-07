"""Stage-local paths, scoped data access and append-only execution ledger."""
from __future__ import annotations
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.evidence.guard import install_test_lock
from agent_error.representations import fingerprint
from agent_error.io import sha256, write_json

OUT = Path(os.environ.get('AFR_FINAL_RESULTS', 'results/final_consistency'))
ART = Path(os.environ.get('AFR_FINAL_ARTIFACTS', 'artifacts/final_consistency'))
OLD = json.loads(Path('configs/history_models.json').read_text())
install_test_lock()

def event(name, status, **details):
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'ledger.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (OUT/'ledger.jsonl').open('a') as f:
            f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), name=name,
                                    status=status, **details), allow_nan=False)+'\n')

def once(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    write_json(path,value)

def source_hashes():
    paths=list(Path('src/agent_error/final_consistency').glob('*.py'))
    paths += [Path(p) for p in ['src/agent_error/evidence/models.py','src/agent_error/evidence/training.py',
              'src/agent_error/episodes/relations.py','src/agent_error/episodes/metrics.py',
              'src/agent_error/monitoring/selection.py','configs/final_consistency/protocol.json',
              'docs/final_consistency_protocol.md']]
    return {str(p):sha256(p) for p in paths if p.exists()}

class ScopedData:
    def __init__(self):
        self.plans=json.loads((OUT/'partitions.json').read_text())
        self.meta=pd.read_csv(OUT/'partition_manifest.csv').drop_duplicates('index').set_index('index').sort_index()
        base=Path('artifacts/representations')/fingerprint(OLD['encoder'])
        arrays=[];ids=[]
        for split in ('train','dev'):
            with np.load(base/f'{split}.npz') as z:
                arrays.append(z['u'].copy());ids.extend(z['ids'].tolist())
        self.u=np.concatenate(arrays);assert ids==self.meta.example_id.tolist()
        self.cache={}

    def load(self,plan,part):
        if plan not in ('screen','outer1','outer2','outer3'):raise ValueError('Only original train/dev plans permitted')
        if part not in ('fit','selection','calibration','evaluation'):raise ValueError(part)
        if part=='calibration' and not (OUT/'selection_manifest.json').exists():raise PermissionError('Freeze all S selections before C')
        if part=='evaluation' and not (OUT/'calibration_manifest.json').exists():raise PermissionError('Freeze all C thresholds before E')
        indices=self.plans[plan][part];allowed=self.meta.loc[indices,'example_id'].tolist()
        needed=set(allowed)-self.cache.keys()
        if needed:
            for split in ('train','dev'):
                with open(f'data/processed/{split}.jsonl') as f:
                    for line in f:
                        match=re.search(r'"example_id"\s*:\s*"([^"\\]+)"',line);assert match
                        if match[1] in needed:
                            e=json.loads(line);assert e['split']==split;self.cache[e['example_id']]=e
        examples=[self.cache[eid] for eid in allowed]
        assert all(e['leakage_group_id']==self.meta.loc[i,'leakage_group_id'] for i,e in zip(indices,examples))
        event('data_access','authorized',plan=plan,partition=part,steps=len(examples))
        return indices,examples

    def validate(self):
        for plan in ('screen','outer1','outer2','outer3'):
            groups={part:set(self.meta.loc[ix,'leakage_group_id']) for part,ix in self.plans[plan].items()}
            for a in groups:
                for b in groups:
                    if a!=b:assert not groups[a]&groups[b],(plan,a,b)
