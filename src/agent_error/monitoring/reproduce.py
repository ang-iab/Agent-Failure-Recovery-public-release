"""One isolated Wh bank repeat on F/S only; never re-evaluate C or E."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from agent_error.io import write_json
from agent_error.evidence.training import MemoryInputs
from .common import OUT,ART,ScopedData,event
from .banks import run_bank

def run(device):
    assert (OUT/'selection_manifest.json').exists()
    data=ScopedData();mem=MemoryInputs(data.u,device)
    actual=run_bank(data,'outer1','Wh',467,.0003,device,mem,root=OUT/'reproduction',art=ART/'reproduction')
    old=json.loads((OUT/'banks'/actual['bank_id']/'complete.json').read_text())
    difference=0.;state_equal=True
    for a,b in zip(old['candidates'],actual['candidates']):
        pa=np.load(a['selection_probability_path'])['probabilities'];pb=np.load(b['selection_probability_path'])['probabilities']
        difference=max(difference,float(np.abs(pa-pb).max()))
        sa=torch.load(a['checkpoint'],weights_only=False,map_location='cpu')['state'];sb=torch.load(b['checkpoint'],weights_only=False,map_location='cpu')['state']
        state_equal &= all(torch.equal(sa[k],sb[k]) for k in sa)
    result={'bank':actual['bank_id'],'epochs':len(actual['candidates']),'max_selection_probability_difference':difference,
        'all_checkpoint_tensors_identical':state_equal,'C_E_inference_repeated':False,'independent_fit_count_for_analysis':0}
    write_json(OUT/'reproducibility.json',result);event('reproduction','complete',**result)
    assert difference==0 and state_equal

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');run(p.parse_args().device)
