"""Train/dev-only experiment commands. No original-test evaluation option exists."""
from __future__ import annotations
import argparse,json,time,traceback,gc,resource
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from agent_error.io import write_json,sha256
from agent_error.evaluation import evaluate_by_domain
from agent_error.history_analysis import transitions
from agent_error.history_linear import fit_linear
from agent_error.history_neural import train_neural,predict_checkpoint,pooled_features
from .common import OUT,ART,CONFIG,OLD,dataset,ledger_event,source_hashes
from .partitions import build
from .features import FeatureBank,role_pool
from .training import MemoryInputs,fit_head,predict_head,sanity
from .alarms import calibrate,monitor


def model_id(cfg):
    return cfg['name']+'_s'+str(cfg['seed'])

def default_config(family,**kwargs):
    return {'family':family,'name':family,'seed':467,'hidden':64 if family.startswith('W') else 128,'dropout':.2,'learning_rate':.001,'weight_decay':1e-4,'max_epochs':20,'patience':4,'batch_size':64,**kwargs}

def legacy(family,seed=467):
    return default_config(family,seed=seed,learning_rate=.001 if family=='E1' else .0003,window=0 if family=='E1' else None,hidden=128,max_epochs=30,patience=5,gradient_clip=1.,batch_steps=128,batch_trajectories=16)

def screen_configs():
    configs=[]
    for family in ['L0','L1','D0','D1']:
        for c in [.1,1.]:configs.append(default_config(family,name=f'{family}_C{c:g}'+('_v2' if family=='D1' else ''),C=c))
    for history in [False,True]:
        for c in [.1,1.]:
            for weight in [.5,1.]:
                family='H1' if history else 'H0';configs.append(default_config(family,name=f'{family}_C{c:g}_w{weight:g}'+('_v2' if history else ''),C=c,history=history,dense_weight=weight))
    for family in ['Qonly','AOonly','Structure','DomainDiagnostic']:configs.append(default_config(family,C=1.))
    configs.extend([legacy(f) for f in ['E1','E2','E3']])
    configs.extend([default_config('RPool',learning_rate=.0003),default_config('QPool',learning_rate=.0003)])
    for family in ['W0','Wc','Wh','Wg']:
        for lr in [.001,.0003]:configs.append(default_config(family,name=f'{family}_lr{lr:g}',learning_rate=lr))
    for history in [False,True]:
        configs.append(default_config('J',name=f'J_frozen_h{int(history)}',history=history,adapt=False,max_epochs=5,patience=2))
        for lr in [1e-5,3e-5]:configs.append(default_config('J',name=f'J_adapt_h{int(history)}_lr{lr:g}',history=history,adapt=True,encoder_lr=lr,max_epochs=5,patience=2))
    return configs

class Experiment:
    def __init__(self,device='cuda'):
        self.examples,self.u,self.ntrain=dataset();self.device=device
        self.plans=json.loads((OUT/'partitions.json').read_text()) if (OUT/'partitions.json').exists() else build(self.examples,self.ntrain)
        self.banks={};self.memory=None
    def bank(self,plan):
        if plan not in self.banks:self.banks[plan]=FeatureBank(self.examples,self.u,self.plans[plan]['fit'],plan)
        return self.banks[plan]
    def mem(self):
        if self.memory is None:self.memory=MemoryInputs(self.u,self.device)
        return self.memory
    def examples_at(self,ids):return [self.examples[i] for i in ids]
    def run(self,cfg,plan='screen'):
        runid=plan+'__'+model_id(cfg);path=OUT/'runs'/runid;checkpoint=ART/'models'/f'{runid}.pt'
        if (path/'complete.json').exists():return json.loads((path/'complete.json').read_text())
        if (path/'failed.json').exists():raise RuntimeError(f'Previously failed {runid}; inspect and explicitly record retry first')
        path.mkdir(parents=True,exist_ok=True);write_json(path/'config.json',cfg)
        parts=self.plans[plan];fit=parts['fit'];sel=parts['selection'];family=cfg['family']
        ledger_event(runid,'running',config=cfg,partition=plan,source_hashes=source_hashes());started=time.perf_counter()
        if self.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        try:
            if family in ['E1','E2','E3']:
                _,info=train_neural(self.u[fit],self.u[sel],self.examples_at(fit),self.examples_at(sel),cfg,path,checkpoint,self.device)
                predict=lambda ids:(predict_checkpoint(checkpoint,self.u[ids],self.examples_at(ids),self.device),None)
            elif family.startswith('W') or family in ['RPool','QPool']:
                x=role_pool(self.u,self.examples) if family=='RPool' else pooled_features(self.u,self.examples,None) if family=='QPool' else None
                m,s,info=fit_head(self.examples,fit,sel,cfg,path,checkpoint,data=self.mem() if family.startswith('W') else None,x=x,device=self.device);del m
                predict=lambda ids:predict_head(checkpoint,ids,data=self.mem() if family.startswith('W') else None,x=x,device=self.device)
            elif family=='J':
                from .joint import fit_joint,predict_joint
                info=fit_joint(self.examples,fit,sel,cfg,path,checkpoint,self.device)
                predict=lambda ids:(predict_joint(checkpoint,ids,self.device),None)
            else:
                t=time.perf_counter();features=self.bank(plan).features(cfg);feature_seconds=time.perf_counter()-t
                t=time.perf_counter();model=fit_linear(features[fit],np.array([self.examples[i]['label'] for i in fit]),cfg['C'],cfg['seed']);training_seconds=time.perf_counter()-t
                checkpoint=checkpoint.with_suffix('.joblib');checkpoint.parent.mkdir(parents=True,exist_ok=True)
                joblib.dump({'model':model,'config':cfg,'preprocessing_plan':plan,'fit_example_ids':[self.examples[i]['example_id'] for i in fit]},checkpoint)
                from threadpoolctl import threadpool_limits
                def predict(ids):
                    with threadpool_limits(limits=1):return model.predict_proba(features[ids]),None
                info={'config':cfg,'trainable_parameters':int(model.coef_.size+model.intercept_.size),'feature_dimension':features.shape[1],'fit_steps':len(fit),'fit_groups':len({self.examples[i]['leakage_group_id'] for i in fit}),'training_seconds':training_seconds,'feature_construction_seconds':feature_seconds,'iterations':model.n_iter_.tolist(),'checkpoint':str(checkpoint)}
                write_json(path/'training.json',info)
            # Calibration labels never affect model/checkpoint or configuration selection.
            cp,_=predict(parts['calibration']);calibrations=[calibrate(self.examples_at(parts['calibration']),cp[:,0],target) for target in CONFIG['calibration_targets']]
            write_json(path/'calibration.json',{'group_ids':sorted({self.examples[i]['leakage_group_id'] for i in parts['calibration']}),'example_ids':[self.examples[i]['example_id'] for i in parts['calibration']],'operating_points':calibrations})
            self.save_predictions(path,'calibration',parts['calibration'],cp,None)
            metrics={}
            for key in ['selection','evaluation']:
                if key not in parts:continue
                ids=parts[key];t=time.perf_counter();probs,gates=predict(ids);seconds=time.perf_counter()-t
                assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
                ex=self.examples_at(ids);pred=probs.argmax(1)-1
                metrics[key]={'classification':evaluate_by_domain(ex,pred),'transitions':transitions(ex,pred),'alarm_operating_points':[{'calibration':cal,'evaluation':monitor(ex,probs[:,0],cal['threshold'])} for cal in calibrations],'inference_seconds':seconds,'groups':len({e['leakage_group_id'] for e in ex})}
                if gates is not None and family.startswith('W'):
                    has=self.mem().arrays['ids'][ids,24:].max(1)>=0
                    metrics[key]['gates']={'mean_all':float(gates.mean()),'n_nonempty':int(has.sum()),'nonempty_quantiles':np.quantile(gates[has],[0,.1,.5,.9,1]).tolist() if has.any() else [],'fraction_below_05':float(np.mean(gates[has]<.05)) if has.any() else None,'fraction_above_95':float(np.mean(gates[has]>.95)) if has.any() else None}
                self.save_predictions(path,key,ids,probs,gates)
            write_json(path/'metrics.json',metrics)
            summary={'run_id':runid,'config':cfg,'plan':plan,'training':info,'selection_macro_f1':metrics['selection']['classification']['all']['macro_f1'],'evaluation_macro_f1':metrics.get('evaluation',{}).get('classification',{}).get('all',{}).get('macro_f1'),'wall_seconds':time.perf_counter()-started,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'original_test_used':False,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if self.device.startswith('cuda') else 0,'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'device':self.device}
            write_json(path/'complete.json',summary);ledger_event(runid,'complete',summary_path=str(path/'complete.json'),macro_f1=summary['selection_macro_f1'],evaluation_macro_f1=summary['evaluation_macro_f1'])
            print(runid,'selection',round(summary['selection_macro_f1'],4),'evaluation',summary['evaluation_macro_f1'],'seconds',round(summary['wall_seconds'],1),flush=True)
            gc.collect();return summary
        except Exception as e:
            error={'error':repr(e),'traceback':traceback.format_exc()};write_json(path/'failed.json',error);ledger_event(runid,'failed',**error);raise
    def save_predictions(self,path,part,ids,probs,gates):
        rows=[]
        for j,i in enumerate(ids):
            e=self.examples[i];rows.append({k:e[k] for k in ['example_id','trajectory_id','task_id','leakage_group_id','domain','message_index','step_index','label']}|{'prediction':int(probs[j].argmax()-1),'prob_-1':float(probs[j,0]),'prob_0':float(probs[j,1]),'prob_1':float(probs[j,2]),'gate':float(gates[j]) if gates is not None else None})
        pd.DataFrame(rows).to_csv(path/f'{part}_predictions.csv',index=False)

def promote():
    runs=[json.loads(p.read_text()) for p in (OUT/'runs').glob('screen__*/complete.json')]
    superseded=json.loads((OUT/'superseded_runs.json').read_text())['run_ids'] if (OUT/'superseded_runs.json').exists() else []
    runs=[r for r in runs if r['run_id'] not in superseded]
    chosen=[]
    for prefix in ['H','W','J']:
        candidates=[r for r in runs if r['config']['family'].startswith(prefix) and r['config']['seed']==467]
        def key(r):
            m=json.loads((OUT/'runs'/r['run_id']/'metrics.json').read_text())['selection']['classification']['all']
            return (-r['selection_macro_f1'],m['clean_trajectory_false_alarm_rate'],r['training']['trainable_parameters'])
        best=sorted(candidates,key=key)[0];chosen.append(best['config'])
    controls=[default_config('L1',name='L1_C1',C=1.),legacy('E1'),legacy('E2'),legacy('E3')]
    manifest={'new_shortlist':chosen,'outer_controls':controls,'transfer_controls':[controls[0],controls[-1]],'seeds':CONFIG['seeds'],'rationale':'Best original-development macro-F1 within each preregistered family; all use same calibration-reserved fitting groups. No original test used. Kept negative family results.','source_hashes':source_hashes(),'partition_sha256':sha256(OUT/'partition_manifest.csv'),'data_hashes':{split:sha256(Path('data/processed')/f'{split}.jsonl') for split in ['train','dev']},'protocol_sha256':sha256(Path('docs/evidence_protocol.md')),'analysis_plan_sha256':sha256(OUT/'analysis_plan.json'),'screening_runs':{r['run_id']:r['selection_macro_f1'] for r in runs},'preprocessing':{'encoder':OLD['encoder'],'candidate_config':json.loads((OUT/'memory_manifest.json').read_text())},'original_test_authorized':False,'evaluation_policy':'Outer and target folds evaluated once; epochs chosen solely on inner/source selection, thresholds on disjoint calibration.'}
    dest=OUT/'frozen_shortlist.json';assert not dest.exists(),'Do not overwrite a frozen shortlist';write_json(dest,manifest);ledger_event('shortlist','frozen',manifest_sha256=sha256(dest))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['sanity','screen','train','promote','seeds','ablations','outer','transfer']);p.add_argument('--families',nargs='*');p.add_argument('--device',default='cuda');p.add_argument('--plan',default='screen');p.add_argument('--config',type=Path);args=p.parse_args()
    if args.command=='promote':promote();return
    exp=Experiment(args.device)
    if args.command=='sanity':write_json(OUT/'attention_sanity.json',sanity(exp.mem(),exp.examples,exp.plans['screen']['fit'],args.device));return
    if args.command=='train':exp.run(json.loads(args.config.read_text()),args.plan);return
    if args.command=='screen':
        configs=screen_configs();write_json(OUT/'screen_configs.json',configs)
        for cfg in configs:
            if not args.families or cfg['family'] in args.families:exp.run(cfg)
    else:
        manifest=json.loads((OUT/'frozen_shortlist.json').read_text())
        if args.command=='ablations':
            completed=[json.loads(p.read_text()) for p in (OUT/'runs').glob('screen__*/complete.json')]
            for family in ['W0','Wc','Wh']:
                candidate=max([r for r in completed if r['config']['family']==family and r['config']['seed']==467],key=lambda r:r['selection_macro_f1'])
                for seed in CONFIG['seeds']:exp.run(dict(candidate['config'],seed=seed))
        elif args.command=='seeds':
            configs=[c for c in manifest['new_shortlist']+manifest['outer_controls'] if c['family'] not in ['L1','H0','H1']]
            for c in configs:
                for seed in CONFIG['seeds']:exp.run(dict(c,seed=seed))
        else:
            controls=manifest['outer_controls'] if args.command=='outer' else manifest['transfer_controls']
            plans=[k for k in exp.plans if k.startswith('outer' if args.command=='outer' else 'transfer_')]
            for plan in plans:
                for cfg in controls+manifest['new_shortlist']:exp.run(cfg,plan)
                exp.banks.clear();gc.collect()

if __name__=='__main__':main()
