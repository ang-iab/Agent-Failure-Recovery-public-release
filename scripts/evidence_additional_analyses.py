"""Pre-outer focused contrasts and measured end-to-end cost accounting."""
import json
from pathlib import Path
import pandas as pd
from agent_error.evidence.common import OUT,CONFIG,dataset
from agent_error.io import write_json
from agent_error.history_analysis import group_bootstrap

ex,_,n=dataset();plan=json.loads((OUT/'focused_contrasts.json').read_text());intervals={}
for left,right in plan['contrasts']:
    paths=lambda name:sorted((OUT/'runs').glob(f'screen__{name}_s*/selection_predictions.csv'))
    lp,rp=paths(left),paths(right)
    if not lp or not rp:continue
    pred=lambda ps:[pd.read_csv(p).prediction.to_numpy() for p in ps]
    intervals[right+'_minus_'+left]=group_bootstrap(ex[n:],pred(lp),pred(rp),replicates=2000)
write_json(OUT/'focused_development_intervals.json',intervals)
cost={}
for split in ['train','dev']:
    meta=json.loads((Path('results/history_models/representations')/f'{split}_embedding_manifest.json').read_text())
    cost[split+'_original_component_encoding_seconds']=meta['encoder_seconds']
cost['message_chunk_encoding_seconds']=json.loads((OUT/'memory_manifest.json').read_text())['encoder_seconds']
cost['joint_packet_encoding']=json.loads((OUT/'joint_encoding_cost.json').read_text())
if (OUT/'pipeline_profile.json').exists():cost['independent_fresh_message_cache_profile']=json.loads((OUT/'pipeline_profile.json').read_text())
cost['limits']='Frozen current components and per-message chunks are reused across models. Original total first-build chunk timer unavailable due to documented bug; the independent fresh-message-cache rebuild records valid whole-stage timing with current-component caches explicitly warm. CPU RSS unavailable for early screening. Inference includes model loading where applicable, GPU timings depend on shared hardware load. Encoding, retrieval, and classifier costs must not be conflated.'
write_json(OUT/'encoding_cost_accounting.json',cost)
print(json.dumps(intervals,indent=2))
