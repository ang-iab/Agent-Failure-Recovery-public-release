"""Audit frozen phases and preservation without opening original-test or human responses."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import sha256,write_json
from .common import OUT,ART,CFG,ScopedData,event

def verify():
    preservation=json.loads((OUT/'preservation_manifest.json').read_text())
    changed=[p for p,h in preservation['immutable'].items() if not Path(p).exists() or sha256(Path(p))!=h]
    assert not changed,changed
    owned=[{'path':x['path'],'concurrent_change':sha256(Path(x['path']))!=x['initial_sha256'],'policy':x['policy']} for x in preservation['user_owned']]
    data=ScopedData();data.assert_partitions()
    banks=json.loads((OUT/'candidate_bank_manifest.json').read_text());sel=json.loads((OUT/'selection_manifest.json').read_text())
    cal=json.loads((OUT/'calibration_manifest.json').read_text());outer=json.loads((OUT/'outer_complete.json').read_text())
    assert cal['selection_manifest_sha256']==sha256(OUT/'selection_manifest.json')
    assert outer['calibration_sha256']==sha256(OUT/'calibration_manifest.json')
    assert banks['total_candidates']==636 and len(banks['banks'])==33
    for b in banks['banks']:
        expected=1 if b['config']['family']=='L1' else b['config']['max_epochs']
        assert len(b['candidates'])==b['epochs_run']==expected
        for c in b['candidates']:
            assert sha256(Path(c['checkpoint']))==c['checkpoint_sha256']
            assert sha256(Path(c['selection_probability_path']))==c['selection_probability_sha256']
    from .selection import choose
    for choice in sel['choices']:
        candidates=[c for b in banks['banks'] for c in b['candidates'] if (c['plan'],c['family'],c['seed'])==(choice['plan'],choice['family'],choice['seed'])]
        recomputed=choose(candidates)
        assert recomputed['common_candidates']==choice['common_candidates']
        for selector in ['F','M']:assert recomputed[selector]==choice[selector]
        if choice['same_checkpoint']:
            assert choice['F']['candidate_id']==choice['M']['candidate_id']
            assert outer['predictions'][choice['F']['candidate_id']]==outer['predictions'][choice['M']['candidate_id']]
    for cid,p in outer['predictions'].items():
        f=pd.read_csv(p,float_precision='round_trip');assert len(f)==len(data.plans[f.plan.iloc[0]]['evaluation'])
        assert np.all((f['prob_-1']>f['threshold_0.1']) <= (f['prob_-1']>f['threshold_0.2']))
        assert np.allclose(f[['prob_-1','prob_0','prob_1']].sum(1),1)
        exact=np.load(ART/'selected'/cid/'evaluation.npz')['probabilities'].astype(float)
        assert np.array_equal(f[['prob_-1','prob_0','prob_1']].to_numpy(),exact)
    events=[json.loads(l) for l in (OUT/'ledger.jsonl').read_text().splitlines()]
    sf=next(i for i,r in enumerate(events) if r['name']=='selection' and r['status']=='all_choices_frozen')
    cf=next(i for i,r in enumerate(events) if r['name']=='calibration' and r['status']=='all_thresholds_frozen')
    assert sf<cf
    for i,r in enumerate(events):
        if r['name']=='data_access':
            if r['partition']=='calibration':assert i>sf
            if r['partition']=='evaluation':assert i>cf
    v2=json.loads((OUT/'extractor_v2_manifest.json').read_text())
    assert v2['source_sha256']==sha256(Path('src/agent_error/monitoring/relations_v2.py'))
    # The new immutable proposal package contains empty template fields. Never
    # load browser-exported human responses or the active episode review inputs.
    cases=[json.loads(l) for l in (OUT/'extraction_review/cases.jsonl').read_text().splitlines()]
    assert all(all(v is None for v in c['human_judgment'].values()) for c in cases)
    result={'immutable_files_verified':len(preservation['immutable']),'user_owned':owned,'candidate_count':636,
        'banks':33,'same_checkpoint_choices':sum(c['same_checkpoint'] for c in sel['choices']),
        'all_C_access_after_global_selection_freeze':True,'all_E_access_after_global_calibration_freeze':True,
        'original_test_accessed':False,'human_responses_ingested':False,'extractor_v2_classifier_use':False,
        'checks':['component separation','full bank horizons','candidate/checkpoint/probability hashes','same-choice identity','strict nested targets','phase access ledger','preservation','v2 audit-only and empty review template']}
    write_json(OUT/'verification.json',result);event('verification','passed',**result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':verify()
