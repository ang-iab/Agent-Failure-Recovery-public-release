"""Verify fixed artifacts and permitted prediction joins without rerunning inference."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import sha256
from .common import OUT,ART,ScopedData,once,event

def verify():
    initial=json.loads((OUT/'preservation.json').read_text());changed=[]
    for name,expected in initial['initial_hashes'].items():
        if sha256(Path(name))!=expected:changed.append(name)
    assert not changed,changed
    data=ScopedData();data.validate();selection=json.loads((OUT/'selection_manifest.json').read_text());cal=json.loads((OUT/'calibration_manifest.json').read_text())
    assert cal['selection_sha256']==sha256(OUT/'selection_manifest.json')
    done=json.loads((OUT/'outer_complete.json').read_text());joins=0
    for c in selection['choices']:
        cid=c['candidate_id'];assert sha256(Path(c['checkpoint']))==c['checkpoint_sha256']
        part='selection' if c['plan']=='screen' else 'evaluation';indices,ex=data.load(c['plan'],part)
        path=(done['development_predictions'] if part=='selection' else done['predictions'])[cid]
        f=pd.read_csv(path,float_precision='round_trip');assert f.example_id.tolist()==[e['example_id'] for e in ex]
        assert f.label.tolist()==[e['label'] for e in ex];assert f.leakage_group_id.tolist()==[e['leakage_group_id'] for e in ex]
        p=f[['prob_-1','prob_0','prob_1']].to_numpy();assert np.allclose(p.sum(1),1,atol=1e-6)
        assert np.array_equal(f.prediction.to_numpy(),p.argmax(1)-1)
        for a in [.1,.2]:assert (f[f'threshold_{a:g}']==cal['items'][cid]['thresholds'][str(a)]['threshold']).all()
        assert np.all((p[:,0]>f.threshold_0_1) <= (p[:,0]>f.threshold_0_2)) if 'threshold_0_1' in f else np.all((p[:,0]>f['threshold_0.1']) <= (p[:,0]>f['threshold_0.2']))
        joins+=len(f)
    # Review input artifacts are immutable; responses intentionally live elsewhere.
    review_counts={}
    for kind in ['extraction','final_model']:
        root=OUT/'reviews'/kind;m=json.loads((root/'manifest.json').read_text());assert sha256(root/'examples.json')==m['examples_sha256']
        records=json.loads((root/'examples.json').read_text());assert len({r['example_id'] for r in records})==len(records)
        for r in records:
            assert r['human_judgment']['status']=='pending'
            assert all(v=='' for k,v in r['human_judgment'].items() if k!='status')
            ctx=r['allowed_context'];assert all(x['source_message']<=ctx['prediction_endpoint'] for x in ctx['messages'])
        review_counts[kind]=len(records)
    result={'prior_hashed_artifacts_preserved':len(initial['initial_hashes']),'changed_prior_artifacts':changed,
        'selected_checkpoints':len(selection['choices']),'prediction_label_group_joins':joins,
        'review_inputs_verified':review_counts,'human_responses_ingested':False,'test_access':False,
        'isolated_reproduction':json.loads((OUT/'reproduction/verification.json').read_text())}
    once(OUT/'verification.json',result);event('verification','complete',**result);print(result)

if __name__=='__main__':verify()
