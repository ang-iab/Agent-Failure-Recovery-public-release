"""Release boundary and portable entry-point fixtures; no benchmark payloads."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from agent_error.release import allowed_raw_rows, copy_exact


def test_raw_authorization_precedes_decoding(tmp_path):
    from agent_error.data import DOMAINS
    for domain in DOMAINS:
        p=tmp_path/domain/'test.jsonl';p.parent.mkdir(parents=True)
        p.write_text('')
    allowed={'data_source':'bfcl','query_index':1,'sample_index':0,'messages':[]}
    # An unauthorized body cannot even be parsed as JSON; the metadata is sufficient to reject it.
    denied='{"data_source":"bfcl","query_index":2,"sample_index":0,"messages": INVALID}\n'
    (tmp_path/'bfcl/test.jsonl').write_text(json.dumps(allowed)+'\n'+denied)
    rows=list(allowed_raw_rows(tmp_path,{'bfcl:1:0':{'split':'train'}}))
    assert len(rows)==1 and rows[0][0]['query_index']==1


def test_copy_refuses_overwrite(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b';a.write_text('first');copy_exact(a,b)
    a.write_text('different')
    with pytest.raises(FileExistsError):copy_exact(a,b)


def test_package_import_always_installs_test_lock():
    code="import agent_error; open('data/processed/test.jsonl')"
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    assert result.returncode!=0 and 'Original test is locked' in result.stderr


def test_public_manifest_has_no_protected_payload():
    from agent_error.evidence.guard import forbidden_path
    manifest=json.loads(Path('manifests/external_artifacts.json').read_text())
    assert all(not forbidden_path(item['path']) for item in manifest['files'])
