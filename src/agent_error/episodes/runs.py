"""Bounded inner-selected experiments; outer inference follows frozen choice files."""
from __future__ import annotations
import argparse
import gc
import json
import resource
import shutil
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from agent_error.io import write_json,sha256
from agent_error.evaluation import evaluate_by_domain
from agent_error.history_analysis import transitions
from agent_error.history_neural import train_neural,predict_checkpoint
from agent_error.evidence.training import MemoryInputs,fit_head,predict_head
from agent_error.evidence.partitions import validate_partition
from agent_error.evidence.alarms import calibrate
from agent_error.evidence.memory import ROOT as MEMORY_ROOT
from .common import OUT,ART,OLD,CONFIG,dataset,event,hashes
from .metrics import compare_legacy
from .predictions import validate_frame,load_previous

def base_config(family: str,seed: int,lr: float | None=None) -> dict:
    source='E3' if family=='E3' else f'{family}_lr0.001'
    config=json.loads((OLD/'runs'/f'screen__{source}_s467/config.json').read_text())
    config['seed']=seed
    if lr is not None:config['learning_rate']=lr
    config['name']='E3' if family=='E3' else f'{family}_lr{config["learning_rate"]:g}'
    return config

def run_id(config: dict,plan: str) -> str:
    return f'{plan}__{config["name"]}_s{config["seed"]}'

def feature_contract() -> dict:
    files=[Path('data/processed')/f'{s}.jsonl' for s in ['train','dev']]
    files += [MEMORY_ROOT/'candidates.npz',MEMORY_ROOT/'vectors.npy',OLD/'memory_manifest.json',
              OUT/'partitions.json',OUT/'partition_manifest.csv',
              Path('src/agent_error/history_neural.py'),Path('src/agent_error/evidence/training.py'),
              Path('src/agent_error/evidence/models.py')]
    return {str(p):sha256(p) for p in files}

class Experiment:
    def __init__(self,device='cuda'):
        assert (OUT/'metric_version_manifest.json').exists(),'Metric-only reanalysis must finish before new fits'
        self.ex,self.u,self.n=dataset();self.device=device
        self.parts=json.loads((OUT/'partitions.json').read_text())
        assert sha256(OUT/'partition_manifest.csv')==sha256(OLD/'partition_manifest.csv')
        for p in self.parts.values():validate_partition(self.ex,p)
        self.memory=None;self.relation_arrays=None
        contract=feature_contract();path=OUT/'input_contract.json'
        if path.exists():assert json.loads(path.read_text())==contract,'Inputs or old training implementation changed'
        else:write_json(path,contract)

    def mem(self):
        if self.memory is None:self.memory=MemoryInputs(self.u,self.device)
        return self.memory

    def subset(self,ids):return [self.ex[i] for i in ids]

    def predict(self,complete,ids):
        cfg=complete['config'];checkpoint=Path(complete['checkpoint'])
        if cfg.get('extension'):
            from .training import predict_extended
            return predict_extended(checkpoint,self.ex,self.u,ids,self.mem(),self.device)
        if cfg['family']=='E3':return predict_checkpoint(checkpoint,self.u[ids],self.subset(ids),self.device),None
        return predict_head(checkpoint,ids,data=self.mem(),device=self.device)

    def write_predictions(self,path,part,ids,probs,gates):
        rows=[]
        for j,i in enumerate(ids):
            rows.append({k:self.ex[i][k] for k in ['example_id','trajectory_id','task_id','leakage_group_id','domain','step_index','message_index','label']}|
                {'prediction':int(probs[j].argmax()-1),'prob_-1':float(probs[j,0]),'prob_0':float(probs[j,1]),'prob_1':float(probs[j,2]),'gate':float(gates[j]) if gates is not None else None})
        frame=pd.DataFrame(rows);validate_frame(frame,self.subset(ids));frame.to_csv(path/f'{part}_predictions.csv',index=False)
        return frame

    def metric_record(self,frame,ids,calibrations,inference_seconds):
        ex=self.subset(ids);validate_frame(frame,ex);pred=frame.prediction.to_numpy()
        result={'classification':evaluate_by_domain(ex,pred),'transitions':transitions(ex,pred),
                'inference_seconds':inference_seconds,'groups':len({e['leakage_group_id'] for e in ex}),
                'alarm_operating_points':[]}
        for cal in calibrations:
            legacy,episode=compare_legacy(ex,frame['prob_-1'].to_numpy(),cal['threshold'])
            result['alarm_operating_points'].append({'calibration':cal,'evaluation':legacy,'episode_valid':episode})
        return result

    def candidate(self,cfg,plan):
        assert plan in ['screen','outer1','outer2','outer3'],'No original-test or new transfer fitting is authorized'
        rid=run_id(cfg,plan);path=OUT/'runs'/rid;path.mkdir(parents=True,exist_ok=True)
        if (path/'complete.json').exists():return json.loads((path/'complete.json').read_text())
        if (path/'failed.json').exists():raise RuntimeError(f'Inspect recorded failed run before retry: {rid}')
        parts=self.parts[plan];fit,sel=parts['fit'],parts['selection'];oldpath=OLD/'runs'/rid
        write_json(path/'config.json',cfg);event(rid,'running',config=cfg,source_hashes=hashes())
        started=time.perf_counter()
        try:
            if (oldpath/'complete.json').exists() and not cfg.get('extension'):
                old=json.loads((oldpath/'complete.json').read_text())
                assert old['config']==cfg and old['plan']==plan
                frame,_,_,previous,cal=load_previous(oldpath,self.ex,parts,'selection')
                info=old['training'];counts=np.bincount([self.ex[i]['label']+1 for i in fit],minlength=3).tolist()
                assert info['class_counts']==counts
                assert info.get('fit_steps',info.get('scaler_fit_steps'))==len(fit)
                if 'fit_example_ids' in info:assert info['fit_example_ids']==[self.ex[i]['example_id'] for i in fit]
                for filename in ['training.json','learning_curve.csv','calibration.json','calibration_predictions.csv','selection_predictions.csv']:
                    source=oldpath/filename
                    if source.exists():shutil.copyfile(source,path/filename)
                checkpoint=Path(old['checkpoint']);calibrations=cal['operating_points']
                metrics={'selection':self.metric_record(frame,sel,calibrations,0.)}
                assert metrics['selection']['classification']==previous['classification']
                reuse={'source_run':str(oldpath),'config_identical':True,'partition_identical':True,
                    'checkpoint_sha256':sha256(checkpoint),'input_contract_sha256':sha256(OUT/'input_contract.json'),
                    'old_source_hashes':{str(p):sha256(p) for p in [oldpath/'complete.json',oldpath/'config.json',oldpath/'selection_predictions.csv']}}
                write_json(path/'reuse.json',reuse);reused=True;stage_training=0.
            else:
                checkpoint=ART/'models'/f'{rid}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
                if self.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
                if cfg.get('extension'):
                    from .training import train_extended
                    info=train_extended(self.ex,self.u,fit,sel,cfg,path,checkpoint,self.mem(),self.device)
                elif cfg['family']=='E3':
                    _,info=train_neural(self.u[fit],self.u[sel],self.subset(fit),self.subset(sel),cfg,path,checkpoint,self.device)
                else:
                    model,_,info=fit_head(self.ex,fit,sel,cfg,path,checkpoint,data=self.mem(),device=self.device);del model
                complete={'config':cfg,'checkpoint':str(checkpoint)}
                cp,_=self.predict(complete,parts['calibration'])
                calibrations=[calibrate(self.subset(parts['calibration']),cp[:,0],t) for t in CONFIG['calibration_targets']]
                write_json(path/'calibration.json',{'group_ids':sorted({self.ex[i]['leakage_group_id'] for i in parts['calibration']}),
                    'example_ids':[self.ex[i]['example_id'] for i in parts['calibration']],'operating_points':calibrations})
                self.write_predictions(path,'calibration',parts['calibration'],cp,None)
                start=time.perf_counter();p,g=self.predict(complete,sel);seconds=time.perf_counter()-start
                frame=self.write_predictions(path,'selection',sel,p,g)
                metrics={'selection':self.metric_record(frame,sel,calibrations,seconds)}
                reused=False;stage_training=info['training_seconds']
            write_json(path/'metrics.json',metrics)
            summary={'run_id':rid,'config':cfg,'plan':plan,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
                'training':info,'training_reused':reused,'reused_from':str(oldpath) if reused else None,
                'stage_training_seconds':stage_training,'selection_macro_f1':metrics['selection']['classification']['all']['macro_f1'],
                'input_contract_sha256':sha256(OUT/'input_contract.json'),'source_hashes':hashes(),
                'wall_seconds':time.perf_counter()-started,'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                'peak_gpu_bytes':torch.cuda.max_memory_allocated() if self.device.startswith('cuda') else 0,
                'original_test_used':False,'outer_evaluated':False}
            write_json(path/'complete.json',summary);event(rid,'reused' if reused else 'fit_complete',selection_macro_f1=summary['selection_macro_f1'],stage_training_seconds=stage_training)
            print(rid,'reused' if reused else 'trained','selection',round(summary['selection_macro_f1'],5),flush=True)
            gc.collect();return summary
        except Exception as exc:
            failure={'error':repr(exc),'traceback':traceback.format_exc()};write_json(path/'failed.json',failure);event(rid,'failed',**failure);raise

    def evaluate_outer(self,choice):
        rid=choice['selected_run'];path=OUT/'runs'/rid;run=json.loads((path/'complete.json').read_text())
        if run['outer_evaluated']:return
        parts=self.parts[run['plan']];ids=parts['evaluation'];start=time.perf_counter()
        if run['training_reused']:
            frame,_,_,previous,cal=load_previous(Path(run['reused_from']),self.ex,parts,'evaluation')
            shutil.copyfile(Path(run['reused_from'])/'evaluation_predictions.csv',path/'evaluation_predictions.csv')
            inference=0.
        else:
            p,g=self.predict(run,ids);inference=time.perf_counter()-start
            frame=self.write_predictions(path,'evaluation',ids,p,g)
            cal=json.loads((path/'calibration.json').read_text())
        metrics=json.loads((path/'metrics.json').read_text());metrics['evaluation']=self.metric_record(frame,ids,cal['operating_points'],inference)
        if run['training_reused']:assert metrics['evaluation']['classification']==previous['classification']
        write_json(path/'metrics.json',metrics);run['outer_evaluated']=True;run['evaluation_macro_f1']=metrics['evaluation']['classification']['all']['macro_f1']
        write_json(path/'complete.json',run);event(rid,'outer_evaluated',macro_f1=run['evaluation_macro_f1'],reused_predictions=run['training_reused'])
        print('EVALUATED',rid,round(run['evaluation_macro_f1'],5),flush=True)

    def select(self,method,configs,plan,seed):
        directory=OUT/'choices';directory.mkdir(exist_ok=True);file=directory/f'{plan}__{method}_s{seed}.json'
        if file.exists():choice=json.loads(file.read_text());self.evaluate_outer(choice);return choice
        runs=[self.candidate(c,plan) for c in configs]
        best=sorted(runs,key=lambda r:(-r['selection_macro_f1'],r['config']['learning_rate']))[0]
        choice={'method':method,'plan':plan,'seed':seed,'selected_run':best['run_id'],'selected_config':best['config'],
            'selected_checkpoint_sha256':best['checkpoint_sha256'],'criterion':'inner-selection three-class macro-F1; smaller LR breaks exact ties',
            'candidates':[{k:r[k] for k in ['run_id','selection_macro_f1','training_reused']} for r in runs],
            'source_hashes':hashes(),'input_contract_sha256':sha256(OUT/'input_contract.json'),
            'frozen_before_new_outer_inference':True,'prior_exposure':'Some exact seed-467 candidates have previously evaluated outer predictions; reuse is documented, not an independent new experiment.'}
        write_json(file,choice);event(file.stem,'choice_frozen',manifest_sha256=sha256(file))
        self.evaluate_outer(choice);return choice

def baselines(exp):
    for fold in [1,2,3]:
        for seed in CONFIG['seeds']:
            for family in ['Wh','Wg','E3']:
                rates=CONFIG['attention_learning_rates'] if family!='E3' else [CONFIG['gru_learning_rate']]
                exp.select(family,[base_config(family,seed,lr) for lr in rates],f'outer{fold}',seed)
    event('matched_baselines','complete',methods=['Wh','Wg','E3'],folds=3,seeds=CONFIG['seeds'])

def common_development(exp):
    for seed in CONFIG['seeds']:
        for family in ['Wh','Wg','E3']:
            lr=CONFIG['common_development_learning_rate'] if family!='E3' else CONFIG['gru_learning_rate']
            exp.candidate(base_config(family,seed,lr),'screen')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['baselines','common_dev']);parser.add_argument('--device',default='cuda');a=parser.parse_args()
    exp=Experiment(a.device)
    if a.command=='baselines':baselines(exp)
    else:common_development(exp)

if __name__=='__main__':main()
