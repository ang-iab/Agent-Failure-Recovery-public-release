"""Run only the frozen stage matrix, at most three independent CPU jobs."""
import concurrent.futures,json,subprocess,sys
from pathlib import Path
from agent_error.final_consistency.common import OUT,event
cfg=json.loads(Path('configs/final_consistency/protocol.json').read_text())
assert (OUT/'protocol_freeze.json').exists()
jobs=[]
for plan in ['screen','outer1','outer2','outer3']:
    for family in cfg['new_bank_families']:
        for seed in ([467] if plan=='screen' else cfg['seeds']):
            for rate in cfg['learning_rates']:jobs.append((plan,family,seed,rate))
def run(job):
    plan,family,seed,rate=job;bid=f'{plan}__{family}__seed{seed}__rate{rate:g}'
    if (OUT/'banks'/bid/'complete.json').exists():return bid,'retained'
    cmd=[sys.executable,'-m','agent_error.final_consistency.banks','--plan',plan,'--family',family,'--seed',str(seed),'--rate',str(rate)]
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    with (logs/f'{bid}.log').open('a') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    event('matrix_command','complete' if r.returncode==0 else 'failed',command=cmd,returncode=r.returncode)
    return bid,r.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    for result in pool.map(run,jobs):print(result,flush=True)
