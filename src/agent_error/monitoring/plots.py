"""Standalone figures from frozen metrics; no prediction/threshold changes."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .common import OUT

def plot():
    root=OUT/'figures';root.mkdir(exist_ok=True)
    frame=pd.read_csv(OUT/'pooled_summary.csv');fig,ax=plt.subplots(figsize=(7,4.5))
    colors={'L1':'#526776','GRU':'#246fab','Wh':'#a45233'}
    for (family,target),g in frame.groupby(['family','target']):
        g=g.set_index('selector');x=g.loc[['F','M'],'clean_trajectory_far_mean']*100;y=g.loc[['F','M'],'episode_detection_within_1_mean']*100
        ax.plot(x,y,color=colors[family],linestyle='-' if target==.1 else '--',alpha=.8)
        for selector in ['F','M']:
            ax.scatter(x[selector],y[selector],marker='o' if selector=='F' else '^',color=colors[family],s=70,label=f'{family} {selector}, target {target:.0%}')
    ax.set(xlabel='Realized clean-trajectory FAR (%)',ylabel='Episode detection at onset or next step (%)',title='Frozen C-calibrated operating points; pooled OOF seed means')
    ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2,bbox_to_anchor=(1.02,1));fig.tight_layout();fig.savefig(root/'selection_tradeoff.pdf');fig.savefig(root/'selection_tradeoff.png',dpi=180);plt.close(fig)
    choices=json.loads((OUT/'selection_manifest.json').read_text())['choices']
    c=next(c for c in choices if c['family']=='Wh' and c['seed']==467 and c['plan']=='outer1')
    fig,axes=plt.subplots(1,2,figsize=(8,3.3))
    for ax,selector in zip(axes,['F','M']):
        cid=c[selector]['candidate_id'];r=json.loads((OUT/'stability'/cid/'target_0.1.json').read_text())
        vals=[v['threshold'] for v in r['bootstrap'] if v['threshold'] is not None]
        ax.hist(vals,bins=20,color='#526776');ax.axvline(r['main_calibration_unchanged']['threshold'],color='#a45233',label='Full C threshold')
        ax.set(title=f'Wh outer1 seed467, selector {selector}',xlabel='Incorrect-probability threshold',ylabel='C component-bootstrap draws');ax.legend(fontsize=8)
    fig.suptitle('Fixed checkpoints; C-only variability (not outer performance)',fontsize=11);fig.tight_layout();fig.savefig(root/'calibration_variability.pdf');plt.close(fig)

if __name__=='__main__':plot()
