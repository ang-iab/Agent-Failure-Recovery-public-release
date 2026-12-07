"""Stage paths, authorized data access, and append-only run accounting."""
from __future__ import annotations
import json, re, time, hashlib, platform, importlib.metadata, fcntl, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.data import DOMAINS, trajectory_id
from agent_error.io import write_json, sha256
from agent_error.representations import load_embeddings
from .guard import install_test_lock, load_examples

OUT = Path(os.environ.get('AFR_EVIDENCE_RESULTS','results/evidence_selection'))
ART = Path(os.environ.get('AFR_EVIDENCE_ARTIFACTS','artifacts/evidence_selection'))
CONFIG = json.loads(Path('configs/evidence_selection.json').read_text())
OLD = json.loads(Path('configs/history_models.json').read_text())
ENC = OLD['encoder']

def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'ledger.json').exists():
        write_json(OUT/'ledger.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha256(Path('docs/evidence_protocol.md')),'config':CONFIG,'original_test_authorized':False,'runs':[]})
        write_json(OUT/'test_lock.json',{'original_test':'locked','new_evaluation_authorized':False})
    if not (OUT/'analysis_plan.json').exists():
        write_json(OUT/'analysis_plan.json',json.loads(Path('configs/evidence_analysis.json').read_text()))

def dataset():
    install_test_lock()
    initialize()
    train, dev = load_examples('train'), load_examples('dev')
    u = np.concatenate([load_embeddings(train,'train',ENC),load_embeddings(dev,'dev',ENC)])
    return train+dev, u, len(train)

def authorized_rows(examples):
    """Read metadata first; never deserialize an original-test trajectory's messages."""
    allowed = {e['trajectory_id'] for e in examples}
    for domain in DOMAINS:
        with open(Path('data/raw')/domain/'test.jsonl') as f:
            for line in f:
                fields = {}
                for key in ('data_source','query_index','sample_index'):
                    pattern = r'"'+key+r'"\s*:\s*("[^"\\]*"|\d+)'
                    matches = re.findall(pattern,line)
                    assert len(matches)==1, (key,'ambiguous raw metadata')
                    fields[key] = json.loads(matches[0])
                if trajectory_id(fields) not in allowed:
                    continue
                row = json.loads(line); row['domain']=domain
                assert trajectory_id(row) in allowed
                yield row

def ledger_event(run_id, status, **details):
    initialize()
    path=OUT/'ledger.json'
    with open(OUT/'ledger.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record=json.loads(path.read_text())
        event={'run_id':run_id,'status':status,'utc':datetime.now(timezone.utc).isoformat(),**details}
        record['runs'].append(event)
        tmp=path.with_suffix('.tmp');write_json(tmp,record);tmp.replace(path)
        fcntl.flock(lock,fcntl.LOCK_UN)

def source_hashes():
    return {str(p):sha256(p) for p in sorted(Path('src/agent_error/evidence').glob('*.py'))}

def environment():
    import torch
    return {'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','scikit-learn','numpy','pandas']},'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,'encoder':ENC,'original_test_authorized':False}
