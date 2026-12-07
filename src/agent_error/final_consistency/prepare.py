"""Validate reusable reference banks and freeze the prospective experiment."""
from __future__ import annotations
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import sha256
from .common import OUT,ScopedData,source_hashes,once,event
from .features import signature

def freeze():
    data=ScopedData();data.validate();old=Path('results/monitoring_selection')
    protocol=json.loads(Path('configs/final_consistency/protocol.json').read_text())
    manifest=json.loads((old/'bank_protocol_manifest.json').read_text())
    assert sha256(OUT/'partition_manifest.csv')==manifest['partition_sha256']
    assert sha256(OUT/'partitions.json')==sha256(old/'partitions.json')
    exceptions=[]
    for path,expected in manifest['source_hashes'].items():
        if sha256(Path(path))==expected:continue
        # Prior execution log documents path-only environment overrides added
        # for isolated reproduction. Verify their inverse reproduces exact bytes.
        assert path=='src/agent_error/monitoring/common.py',path
        s=Path(path).read_text().replace('import json, re, fcntl, os','import json, re, fcntl')
        s=s.replace("OUT=Path(os.environ.get('AFR_MONITORING_RESULTS','results/monitoring_selection'))","OUT=Path('results/monitoring_selection')")
        s=s.replace("ART=Path(os.environ.get('AFR_MONITORING_ARTIFACTS','artifacts/monitoring_selection'))","ART=Path('artifacts/monitoring_selection')")
        assert hashlib.sha256(s.encode()).hexdigest()==expected
        exceptions.append({'path':path,'old_sha256':expected,'current_sha256':sha256(Path(path)),
            'verified_change':'only import os and output-root environment overrides; inverse is exact old hash; defaults unchanged',
            'documented_at':'docs/monitoring_execution_log.md:102'})
    for split,expected in manifest['data_hashes'].items():assert sha256(Path(f'data/processed/{split}.jsonl'))==expected
    feature=json.loads((OUT/'feature_manifest.json').read_text());assert feature['signature']==signature()
    for name,digest in feature['files'].items():assert sha256(Path(feature['root'])/name)==digest
    coverage=pd.read_csv(OUT/'applicability_audit.csv');allfit=coverage.query("partition=='screen_fit' and domain=='all'").iloc[0]
    for branch in ('schema','revision'):
        assert allfit[branch+'_available_steps']>=50 and allfit[branch+'_available_components']>=5
    choices=[];banks=[]
    oldchoices=json.loads((old/'selection_manifest.json').read_text())['choices']
    for plan in ['outer1','outer2','outer3']:
        _,ef=data.load(plan,'fit');_,es=data.load(plan,'selection')
        for family in ['L1','GRU']:
            for seed in ([467] if family=='L1' else [467,468,469]):
                rates=[.1,1.] if family=='L1' else [.0003]
                candidates=[]
                for rate in rates:
                    bid=f'{plan}__{family}__seed{seed}__rate{rate:g}';root=old/'banks'/bid
                    start=json.loads((root/'started.json').read_text());complete=json.loads((root/'complete.json').read_text())
                    assert start['fit_ids']==[e['example_id'] for e in ef]
                    assert start['selection_ids']==[e['example_id'] for e in es]
                    assert complete['epochs_run']==(1 if family=='L1' else 30)
                    for c in complete['candidates']:
                        assert sha256(Path(c['checkpoint']))==c['checkpoint_sha256']
                        assert sha256(Path(c['selection_probability_path']))==c['selection_probability_sha256']
                        with np.load(c['selection_probability_path']) as z:assert z['ids'].tolist()==start['selection_ids']
                    candidates+=complete['candidates'];banks.append({'bank_id':bid,'manifest':str(root/'complete.json'),'sha256':sha256(root/'complete.json')})
                selected=sorted(candidates,key=lambda c:(-c['macro_f1'],c.get('C',c.get('learning_rate')),c['epoch'],c['candidate_id']))[0]
                prior=next(c for c in oldchoices if c['plan']==plan and c['family']==family and c['seed']==seed)['F']
                assert selected['candidate_id']==prior['candidate_id'];choices.append(selected)
    reuse={'reference_banks':banks,'choices':choices,'source_hash_exceptions':exceptions,'exact_checks':['source hashes except proven path-only change','encoder configuration via frozen source config','F/S membership and partition bytes','original train/dev hashes','full fixed-horizon candidate bank','checkpoint/S probability hashes','S macro-F1 tie rule'],
           'new_reference_fits':0,'reused_fits_are_not_independent':True,'refit':['Wh and all new variants on CPU, independently initialized'],
           'remaining_difference':'GRU archived GPU execution; classifier cost not hardware-matched to new CPU Wh rows',
           'no_C_E_predictions_opened':True}
    once(OUT/'reuse_refit_manifest.json',reuse)
    once(OUT/'protocol_freeze.json',{'configuration':protocol,'primary_contrast':['Wh_both','Wh'],
        'applicability':{'schema':True,'revision':True,'human_validation':'pending; provisional source-backed fitting'},
        'source_hashes':source_hashes(),'data_hashes':manifest['data_hashes'],'feature_manifest_sha256':sha256(OUT/'feature_manifest.json'),
        'reuse_manifest_sha256':sha256(OUT/'reuse_refit_manifest.json'),'partition_sha256':sha256(OUT/'partition_manifest.csv'),
        'selection_C_E_metrics_accessed':False})
    event('protocol','frozen',primary='Wh_both minus Wh',max_new_banks=121,reused_banks=len(banks))
    print('Protocol frozen; reusable banks:',len(banks))

if __name__=='__main__':freeze()
