"""One isolated new-model bank repeat; no C/E inference or test access."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from .common import OUT,ART,ScopedData,once,event
from .banks import run_bank

def reproduce():
    assert (OUT/'selection_manifest.json').exists(),'Reproduce only after choices are frozen'
    dest=OUT/'reproduction';art=ART/'reproduction'
    if (dest/'verification.json').exists():raise FileExistsError('One reproduction already complete')
    original=json.loads((OUT/'banks'/'outer1__Wh_both__seed467__rate0.0003'/'complete.json').read_text())
    repeat=run_bank(ScopedData(),'outer1','Wh_both',467,.0003,root=dest,art=art)
    maxdiff=0.;tensors=True;probexact=True
    for a,b in zip(original['candidates'],repeat['candidates']):
        ca=torch.load(a['checkpoint'],map_location='cpu',weights_only=False);cb=torch.load(b['checkpoint'],map_location='cpu',weights_only=False)
        tensors &= all(torch.equal(v,cb['state'][k]) for k,v in ca['state'].items())
        with np.load(a['selection_probability_path']) as za,np.load(b['selection_probability_path']) as zb:
            assert np.array_equal(za['ids'],zb['ids']);pa,pb=za['probabilities'],zb['probabilities']
            maxdiff=max(maxdiff,float(np.max(np.abs(pa-pb))));probexact &= np.array_equal(pa,pb)
    result={'bank':original['bank_id'],'epochs_compared':20,'all_checkpoint_tensors_bitwise_equal':bool(tensors),
        'all_S_probabilities_bitwise_equal':bool(probexact),'max_absolute_probability_difference':maxdiff,
        'C_E_or_test_inference':False,'not_an_independent_experiment':True}
    once(dest/'verification.json',result);event('isolated_reproduction','complete',**result)
    assert tensors and probexact,result
    print(result)

if __name__=='__main__':reproduce()
