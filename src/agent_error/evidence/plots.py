"""Standalone measured-result figures; no original-test artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay,confusion_matrix
from .common import OUT

def run():
    directory=OUT/'figures';directory.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((OUT/'frozen_shortlist.json').read_text());cfgs=manifest['outer_controls']+manifest['new_shortlist']
    fig,axes=plt.subplots(2,4,figsize=(16,7),constrained_layout=True)
    for ax,c in zip(axes.flat,cfgs):
        f=pd.read_csv(OUT/'runs'/f'screen__{c["name"]}_s467'/'selection_predictions.csv')
        ConfusionMatrixDisplay(confusion_matrix(f.label,f.prediction,labels=[-1,0,1]),display_labels=['incorrect','neutral','correct']).plot(ax=ax,colorbar=False,cmap='Blues',values_format='d')
        ax.set_title(c['name']);ax.tick_params(axis='x',rotation=25)
    axes.flat[-1].set_visible(False);fig.suptitle('Original development, seed 467; calibration-reserved fitting groups')
    for ext in ['png','pdf']:fig.savefig(directory/f'development_confusion.{ext}',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for c in cfgs:
        path=OUT/'runs'/f'screen__{c["name"]}_s467'/'learning_curve.csv'
        if not path.exists():continue
        f=pd.read_csv(path);score='selection_macro_f1' if 'selection_macro_f1' in f else 'dev_macro_f1'
        axes[0].plot(f.epoch,f.training_weighted_loss,label=c['name']);axes[1].plot(f.epoch,f[score],label=c['name'])
    axes[0].set(xlabel='Epoch',ylabel='Fitting weighted cross entropy');axes[1].set(xlabel='Epoch',ylabel='Development macro-F1');axes[1].legend(fontsize=8)
    for ext in ['png','pdf']:fig.savefig(directory/f'learning_curves.{ext}',dpi=160)
    plt.close(fig)
    p=OUT/'nested_operating_summary.csv'
    if p.exists() and p.stat().st_size>2:
        f=pd.read_csv(p);fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True)
        for name,g in f.groupby('model'):
            ax.plot(g.clean_false_alarm_rate,g.onset_rate,'o-',label=name)
            for r in g.itertuples():ax.annotate(f'{r.target:.0%}',(r.clean_false_alarm_rate,r.onset_rate),xytext=(3,3),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Realized clean-trajectory false-alarm rate (OOF)',ylabel='Error-onset recall (OOF)',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8)
        for ext in ['png','pdf']:fig.savefig(directory/f'nested_alarm_tradeoff.{ext}',dpi=160)
        plt.close(fig)

if __name__=='__main__':run()
