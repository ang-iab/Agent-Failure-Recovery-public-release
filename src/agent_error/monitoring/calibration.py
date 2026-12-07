"""Calibration diagnostics use C alone and never return replacement main thresholds."""
from __future__ import annotations
import numpy as np
from .selection import threshold
from agent_error.episodes.metrics import episode_metrics

def group_indices(examples):
    return {g:[i for i,e in enumerate(examples) if e['leakage_group_id']==g] for g in sorted({e['leakage_group_id'] for e in examples})}

def repeat_components(examples,scores,groups,draw):
    """Retain multiplicity without merging repeated trajectory IDs in the bootstrap."""
    ex=[];s=[]
    for occurrence,g in enumerate(draw):
        for i in groups[g]:
            ex.append(dict(examples[i],trajectory_id=f'{occurrence}::{examples[i]["trajectory_id"]}'))
            s.append(scores[i])
    return ex,np.asarray(s)

def stability(examples,scores,target,replicates=500,seed=947):
    scores=np.asarray(scores);groups=group_indices(examples);records=[]
    for g,held in groups.items():
        fit=[i for k,ids in groups.items() if k!=g for i in ids]
        cal=threshold([examples[i] for i in fit],scores[fit],target)
        evaluated=None if cal['unavailable'] else episode_metrics([examples[i] for i in held],scores[held],cal['threshold'])
        records.append({'held_component':g,'calibration_components':sorted(set(groups)-{g}),'calibration':cal,
            'held_steps':len(held),'counts':evaluated['counts'] if evaluated else None,'rates':evaluated['rates'] if evaluated else None})
    supported=[r for r in records if r['counts'] is not None]
    totals={k:sum(r['counts'][k] for r in supported) for k in supported[0]['counts']} if supported else {}
    defs=episode_metrics(examples,scores,1.)['rate_definitions']
    rates={k:totals[a]/totals[b] if totals.get(b,0) else None for k,(a,b) in defs.items()}
    rng=np.random.default_rng(seed);keys=sorted(groups);draws=[]
    for b in range(replicates):
        sampled=[keys[i] for i in rng.integers(len(keys),size=len(keys))]
        ex,sc=repeat_components(examples,scores,groups,sampled);cal=threshold(ex,sc,target)
        draws.append({'replicate':b,'draw':sampled,'unique_components':len(set(sampled)),**cal})
    valid=[r['threshold'] for r in draws if r['threshold'] is not None]
    return {'target':target,'main_calibration_unchanged':threshold(examples,scores,target),
        'loco':records,'loco_counts':totals,'loco_rates':rates,'undefined_held_components':sum(r['counts'] is None for r in records),
        'bootstrap':draws,'bootstrap_threshold_quantiles':dict(zip(['q025','q25','q50','q75','q975'],np.quantile(valid,[.025,.25,.5,.75,.975]).tolist())) if valid else None,
        'undefined_bootstrap_draws':len(draws)-len(valid),'replicates':replicates,'seed':seed,
        'interpretation':'C-only diagnostic; fewer calibration groups in LOCO; no new independent data or guarantee; no E threshold evaluation'}
