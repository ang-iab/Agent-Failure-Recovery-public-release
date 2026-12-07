"""Verify stage artifacts without opening original-test examples or predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import sha256,write_json
from .common import OUT,dataset,source_hashes
from .partitions import validate_partition
from .memory import ROOT
from .guard import install_test_lock


def verify():
    install_test_lock();ex,u,n=dataset();parts=json.loads((OUT/'partitions.json').read_text())
    for p in parts.values():validate_partition(ex,p)
    with np.load(ROOT/'candidates.npz') as s:
        assert s['example_ids'].tolist()==[e['example_id'] for e in ex]
        assert np.all(s['ages'][:,:24]==0)
        assert np.all(s['ages'][:,24:][s['ids'][:,24:]>=0]>0)
    provenance=[json.loads(line) for line in (ROOT/'candidate_provenance.jsonl').open()]
    for e,p in zip(ex,provenance):
        assert e['example_id']==p['example_id']
        assert all(r['source_message_index']<=e['prediction_end_index'] for r in p['current'])
        assert all(r['source_message_index']<e['message_index'] and r['role'] in [1,2] and r['source_step_index']<e['step_index'] for r in p['history'])
        if e['observation_text']:assert any(r['role']==2 for r in p['current'])
        assert any(r['role']==1 for r in p['current'])
    runs=[]
    for file in sorted((OUT/'runs').glob('*/complete.json')):
        r=json.loads(file.read_text());assert not r['original_test_used'];assert sha256(Path(r['checkpoint']))==r['checkpoint_sha256'];p=parts[r['plan']]
        cal=json.loads((file.parent/'calibration.json').read_text());assert set(cal['example_ids'])=={ex[i]['example_id'] for i in p['calibration']}
        for name in ['selection','evaluation']:
            if name not in p:continue
            pred=pd.read_csv(file.parent/f'{name}_predictions.csv');assert pred.example_id.tolist()==[ex[i]['example_id'] for i in p[name]]
            assert np.allclose(pred[['prob_-1','prob_0','prob_1']].sum(1),1,atol=1e-5)
            assert np.array_equal(pred.prediction,pred[['prob_-1','prob_0','prob_1']].to_numpy().argmax(1)-1)
        runs.append(r['run_id'])
    # Preservation check reads hashes only, including bytes of historical test artifacts;
    # no deserialization or analysis of original-test examples/predictions.
    # The guard intentionally blocks old prediction reads, so verify other prior files here.
    preservation=json.loads((OUT/'preservation_manifest.json').read_text()) if (OUT/'preservation_manifest.json').exists() else {}
    from .guard import forbidden_path
    entries=preservation.get('files',preservation)
    if isinstance(entries,dict):
        for file,digest in entries.items():
            p=Path(file)
            if p.exists() and p.is_file() and not forbidden_path(p):
                if isinstance(digest,dict):digest=digest.get('sha256')
                if digest and len(digest)==64:assert sha256(p)==digest,('prior artifact modified',file)
    result={'runs_verified':len(runs),'examples_verified':len(ex),'partitions_verified':len(parts),'original_test_used':False,'source_hashes':source_hashes(),'checks':['group-disjoint fit/selection/calibration/evaluation','causal source indices','action and observation slots protected','probability and argmax alignment','calibration identities','checkpoint hashes','unlocked prior-artifact hashes']}
    write_json(OUT/'verification.json',result);print(result)

if __name__=='__main__':verify()
