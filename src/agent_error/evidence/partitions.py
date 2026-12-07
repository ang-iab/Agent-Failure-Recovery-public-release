"""Label-independent inner splits, preserving entire duplicate components."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd
from agent_error.io import write_json
from .common import OUT, CONFIG

def split_groups(examples, indices, seed, selection=.15, calibration=.15):
    bygroup=defaultdict(list)
    for i in indices: bygroup[examples[i]['leakage_group_id']].append(int(i))
    strata=defaultdict(list)
    for group,ids in bygroup.items(): strata[tuple(sorted({examples[i]['domain'] for i in ids}))].append(group)
    rng=np.random.default_rng(seed); buckets={'fit':[],'selection':[],'calibration':[]}
    for _,groups in sorted(strata.items()):
        groups=np.array(sorted(groups));rng.shuffle(groups)
        ncal=max(1,round(len(groups)*calibration)) if calibration else 0
        nsel=max(1,round(len(groups)*selection)) if selection else 0
        assert len(groups)>ncal+nsel
        for key,gs in [('calibration',groups[:ncal]),('selection',groups[ncal:ncal+nsel]),('fit',groups[ncal+nsel:])]:
            buckets[key].extend(i for g in gs for i in bygroup[g])
    return {k:sorted(v) for k,v in buckets.items()}

def validate_partition(examples, parts):
    seen=set()
    for name,indices in parts.items():
        groups={examples[i]['leakage_group_id'] for i in indices}
        assert not seen & groups,(name,'group overlap')
        seen |= groups
        for g in groups:
            assert {i for i,e in enumerate(examples) if e['leakage_group_id']==g}=={i for i in indices if examples[i]['leakage_group_id']==g},'partial component'

def build(examples,ntrain):
    seed=CONFIG['partition_seed']
    screen=split_groups(examples,range(ntrain),seed,selection=0)
    screen['selection']=list(range(ntrain,len(examples)))
    plans={'screen':screen}
    old=pd.read_csv('results/history_models/fold_manifest.csv').set_index('example_id')
    for fold in [1,2,3]:
        outer=[i for i in range(ntrain) if int(old.loc[examples[i]['example_id'],'fold'])==fold]
        inner=[i for i in range(ntrain) if i not in set(outer)]
        plans[f'outer{fold}']={**split_groups(examples,inner,seed+fold),'evaluation':outer}
    for domain in sorted({e['domain'] for e in examples}):
        targetgroups={e['leakage_group_id'] for e in examples if e['domain']==domain}
        target=[i for i,e in enumerate(examples) if e['leakage_group_id'] in targetgroups]
        source=[i for i,e in enumerate(examples) if e['leakage_group_id'] not in targetgroups]
        plans[f'transfer_{domain}']={**split_groups(examples,source,seed+10),'evaluation':target}
    rows=[]; summaries={}
    for plan,parts in plans.items():
        validate_partition(examples,parts)
        summaries[plan]={}
        for part,ids in parts.items():
            summaries[plan][part]={'steps':len(ids),'groups':len({examples[i]['leakage_group_id'] for i in ids}),'trajectories':len({examples[i]['trajectory_id'] for i in ids}),'domains':{str(k):int(v) for k,v in pd.Series([examples[i]['domain'] for i in ids],dtype=str).value_counts().items()}}
            rows.extend({'plan':plan,'partition':part,'index':i,'example_id':examples[i]['example_id'],'leakage_group_id':examples[i]['leakage_group_id'],'task_id':examples[i]['task_id'],'domain':examples[i]['domain']} for i in ids)
    pd.DataFrame(rows).to_csv(OUT/'partition_manifest.csv',index=False)
    write_json(OUT/'partition_summary.json',summaries);write_json(OUT/'partitions.json',plans)
    return plans
