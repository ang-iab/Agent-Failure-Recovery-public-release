"""Final artifact/integrity audit; refuses original-test paths before opening them."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent_error.io import sha256,write_json
from agent_error.evidence.guard import forbidden_path
from agent_error.evidence.partitions import validate_partition
from .common import OUT,OLD,ART,CONFIG,dataset,event,hashes
from .predictions import validate_frame

def run():
    preservation=json.loads((OUT/'preservation_manifest.json').read_text());changed=[]
    for filename,digest in preservation['files'].items():
        assert not forbidden_path(filename),'Do not open locked files, even for integrity hashing'
        p=Path(filename)
        if not p.exists() or sha256(p)!=digest:changed.append(filename)
    assert not changed,changed
    for filename in ['main.bib','authors.tex','icml2021.sty','icml2021.bst']:
        assert sha256(Path('report')/filename)==sha256(Path('report_evidence_selection')/filename)
    ex,_,n=dataset();parts=json.loads((OUT/'partitions.json').read_text())
    for name in ['partitions.json','partition_manifest.csv','partition_summary.json']:
        assert sha256(OUT/name)==sha256(OLD/name)
    for p in parts.values():validate_partition(ex,p)
    rules=json.loads((OUT/'relation_rules_manifest.json').read_text())
    assert rules['extractor_sha256']==sha256(Path('src/agent_error/episodes/relations.py'))
    build=json.loads((OUT/'relation_build.json').read_text());assert build['features_sha256']==sha256(ART/'relations/features.npz')
    candidates=[];predictions=0
    for file in sorted((OUT/'runs').glob('*/complete.json')):
        r=json.loads(file.read_text());assert r['plan'] in ['screen','outer1','outer2','outer3'] and not r['original_test_used']
        assert sha256(Path(r['checkpoint']))==r['checkpoint_sha256']
        cfg=json.loads((file.parent/'config.json').read_text());assert cfg==r['config']
        if cfg.get('extension'):
            for name in ['models.py','training.py','relations.py']:
                source=Path('src/agent_error/episodes')/name;assert r['source_hashes'][str(source)]==sha256(source)
        for part in ['selection','calibration']+(['evaluation'] if r['outer_evaluated'] else []):
            f=pd.read_csv(file.parent/f'{part}_predictions.csv',float_precision='round_trip')
            validate_frame(f,[ex[i] for i in parts[r['plan']][part]]);predictions+=1
        fit=parts[r['plan']]['fit'];counts=np.bincount([ex[i]['label']+1 for i in fit],minlength=3).tolist()
        assert counts==r['training']['class_counts'];candidates.append(r)
    choices=list((OUT/'choices').glob('outer*__*_s*.json'));assert len(choices)==54
    for file in choices:
        c=json.loads(file.read_text());r=json.loads((OUT/'runs'/c['selected_run']/'complete.json').read_text())
        assert c['selected_config']==r['config'] and c['selected_checkpoint_sha256']==r['checkpoint_sha256']
        ranked=sorted(c['candidates'],key=lambda x:(-x['selection_macro_f1'],json.loads((OUT/'runs'/x['run_id']/'config.json').read_text())['learning_rate']))
        assert c['selected_run']==ranked[0]['run_id']
    review=[json.loads(line) for line in (OUT/'review_examples.jsonl').read_text().splitlines()]
    assert len(review)==27 and all(v is None for r in review for v in r['personal_judgment'].values())
    assert len({r['domain'] for r in review[:24]})==4
    reproducibility=json.loads((OUT/'reproducibility_check.json').read_text());assert reproducibility['state_tensors_bitwise_identical'] and reproducibility['extra_outer_evaluations']==0
    report=json.loads((OUT/'report_validation.json').read_text());assert report['sha256']==sha256(Path(report['pdf'])) and report['content_pages']==4
    result={'preserved_prior_files':len(preservation['files']),'changed_prior_files':changed,'partition_manifests_identical':True,
        'original_test_used':False,'candidate_runs':len(candidates),'new_fits':sum(not r['training_reused'] for r in candidates),
        'reused_fits':sum(r['training_reused'] for r in candidates),'selected_outer_runs':len(choices),'prediction_files_identity_checked':predictions,
        'frozen_extractor_and_training_hashes_match':True,'source_hashes':hashes(),'review_records':len(review),'personal_judgments_completed':0,
        'exact_retraining_verified':True,'report_sha256':report['sha256'],'report_pages':[report['content_pages'],report['reference_pages']],
        'remaining_limitations':['author information pending','personal input/annotation review pending','relation coverage and repeated-event identity ambiguity','conditional uncertainty on adaptively reused development folds']}
    write_json(OUT/'verification.json',result);event('final_artifact_verification','passed',**{k:v for k,v in result.items() if k!='source_hashes'})
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))

if __name__=='__main__':run()
