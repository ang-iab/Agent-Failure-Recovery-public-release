"""Continuation paths and append-only accounting; previous stage is read-only."""
from __future__ import annotations
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from agent_error.io import write_json, sha256
from agent_error.evidence.guard import install_test_lock
from agent_error.evidence.common import dataset as previous_dataset

OUT = Path(os.environ.get('AFR_EPISODE_RESULTS', 'results/episode_relations'))
ART = Path(os.environ.get('AFR_EPISODE_ARTIFACTS', 'artifacts/episode_relations'))
OLD = Path('results/evidence_selection')
CONFIG = json.loads(Path('configs/episode_relations.json').read_text())
install_test_lock()

def dataset():
    return previous_dataset()

def event(name: str, status: str, **details) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'ledger.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = OUT/'ledger.json'
        value = json.loads(path.read_text()) if path.exists() else {
            'protocol_sha256': sha256(Path('docs/episode_protocol.md')),
            'configuration': CONFIG, 'original_test_authorized': False, 'events': []}
        value['events'].append({'name': name, 'status': status,
            'utc': datetime.now(timezone.utc).isoformat(), **details})
        tmp = path.with_suffix('.tmp'); write_json(tmp, value); tmp.replace(path)

def hashes() -> dict[str, str]:
    return {str(p): sha256(p) for p in sorted(Path('src/agent_error/episodes').glob('*.py'))}
