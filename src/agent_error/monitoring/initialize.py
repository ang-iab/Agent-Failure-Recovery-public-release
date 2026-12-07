"""Initialize an isolated reproduction root without altering prior results/reviews."""
import json,shutil
from pathlib import Path
from agent_error.io import sha256
from agent_error.evidence.common import environment
from .common import OUT,ART,CFG,once,event,sources

def initialize():
    OUT.mkdir(parents=True,exist_ok=True);ART.mkdir(parents=True,exist_ok=True)
    for name in ['partitions.json','partition_manifest.csv','partition_summary.json']:
        source=Path('results/episode_relations')/name;dest=OUT/name
        if dest.exists():assert sha256(dest)==sha256(source)
        else:shutil.copyfile(source,dest)
    if not (OUT/'preservation_manifest.json').exists():
        prior=json.loads(Path('results/monitoring_selection/preservation_manifest.json').read_text())
        once(OUT/'preservation_manifest.json',prior)
    if not (OUT/'environment.json').exists():once(OUT/'environment.json',environment())
    event('initialization','complete',output=str(OUT),artifacts=str(ART),configuration=CFG,source_hashes=sources())

if __name__=='__main__':initialize()
